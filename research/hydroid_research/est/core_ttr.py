"""CORE-TTR (plan.md section 6, addendum 2, wave 10): the estimation core's effect on time-to-control-ready.

Same executed designs, three estimators, objective = frozen Q1-F1B LQR regret (ROV step + eight) on the F1b truth.

  python -m hydroid_research.est.core_ttr cells --out /tmp/corettr/cells.json [--seeds 600-619]
  python -m hydroid_research.est.core_ttr pilot --design protocol_ls --seed 600 --max-steps 4      (local timing)
  python -m hydroid_research.est.core_ttr analyze --exp docs/experiments/CORE-TTR --results DIR
  cluster runner: main(["--job", J, "--cells", C, "--out", D])

Design cells (mode "design"): one (design, seed). The design (protocol_ls or multisine, Q2-F1B frozen DEV-best
hyperparameters) is executed ONCE on the truth with exactly the Q2-F1B loop (hydroid_research.design.run.run_arm accounting,
same rng draw order, same arm names -> same arm seeds), and every primitive is credited to three estimators:
  ls  plain LS (est.design_adapter.CorePosterior(card, "ls"): no prior information, no EIV, no weights, no lag profile)
  ee  est.core EE (CorePosterior(card, "core"): the design estimator: prior MAP, EIV, effective-variance + lag
      weights, lag profile, structure ensemble)
  oe  est.core OE (est.core.estimate(VehicleLog, method="oe")): the executed segments are also LOGGED as pose
      (x, y, heading) + gyro z with their own sensor noise (separate rng: the design's rng and its velocity /
      acceleration measurements are untouched) and concatenated into one VehicleLog (gaps between primitives; the
      sample mask keeps only in-primitive samples, so no OE segment chain crosses a reset). OE is refitted from
      scratch at every completion that added motion data (multi-start, core defaults), in the scale-free thr_per
      class of the identifier mask, MAP with the card prior mapped by the delta method (+ 2 % per-coordinate class
      slack for the 17 scale-free directions the anchored class does not span); the OE posterior is projected to the
      anchored design coordinates (generalised least squares with the OE FIM covariance) together with the bollard
      load-cell observations (direct reverse-gain observations, as for ls / ee). Before any motion segment the OE
      arm equals the prior + bollard update.
All three use the same anchors (the calibrated forward gains of the design pathway), the same regret evaluation and
the same water-time accounting: estimator choice costs no water time; estimator wall-clock is reported separately.

Log cells (mode "log"): the log pathway. A mission-profile log (hydroid_research.est.logsim, lawnmower, 600 s, defects on)
of the same per-seed F1b ROV (open water, truth = F1b Truth object), mined by est.core (qualification on, OE, prior
MAP as above) -> water time 0; then a 120-s completion manoeuvre (the protocol_ls sequence with bollard pulls removed,
truncated at 120 s water time, executed in the pool exactly as above) and OE on log + completion (the log posterior
as the prior of the completion OE: sequential Gaussian update).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

SUITE = ("step", "eight")
RECIPES = ("lqr",)
ARENA = "pool18x12"
SEEDS = list(range(600, 620))
DESIGNS = ("protocol_ls", "multisine")
EST = ("ls", "ee", "oe")
H_FROZEN = {"protocol_ls": {"amp_scale": 0.6, "t_on": 3.0, "rotations": True},      # Q2-F1B tuning.json DEV-best
            "multisine": {"band": "low", "amp_min": 0.0}}
POS_SD, YAW_SD, GYRO_SD = 0.01, 0.005, 0.005     # OE sensors: position fix (m), heading (rad), gyro z (rad/s)
SG_WIN = 7                                       # pose-derived velocity for the EE initialisation (10 Hz samples)
SLACK = 0.02                                     # scale-free class slack (relative sd) of the OE prior
GAP_S = 3.0                                      # log-clock gap between primitives / pre- and post-roll (s)
LOG_T, LOG_PROFILE, COMPLETION_S = 600.0, "lawnmower", 120.0
# OE refits are independent -> parallel chunks by motion-segment count (cost of a refit ~ linear in segments)
CHUNKS = {"protocol_ls": [(0, 11), (12, 10 ** 6)],
          "multisine": [(0, 11), (12, 16), (17, 20), (21, 23), (24, 10 ** 6)]}


def _jsonable(x):
    from ..design.cluster_runner import _jsonable as J
    return J(x)


# ============================================================================= OE structure / prior / projection
class OEModel:
    """Scale-free thr_per structure of the anchored identifier class, its prior, and the projection back."""

    def __init__(self, cell):
        from . import core as EC
        self.EC = EC
        self.cell = cell
        card = cell.card
        self.va = cell.truth                         # the design pathway's anchor vehicle (calibrated kf, M_RB, B)
        names, f0, J, am = EC.anchored_to_scale_free(self.va, card.mu0)
        self.names = names
        rows = [[] for _ in range(3)]
        for n in names:
            d, f = n.split(":", 1)
            rows["uvr".index(d)].append(f)
        v = card.v
        self.struct = EC.CoreStructure("thr_per", rows, kind="thr", n_act=v.n_act,
                                       B=np.asarray(v.params["B"], float), vehicle=v,
                                       lag_value=np.asarray(v.params["lag"], float), delay_s=float(v.delay_s),
                                       label="mask (scale-free thr_per)")
        assert self.struct.coord_names == names, (self.struct.coord_names, names)
        cov = J @ np.diag(card.sd0 ** 2) @ J.T + np.diag((SLACK * np.abs(f0) + 1e-6) ** 2)
        self.prior = EC.GaussianPrior(names, f0, cov=cov)
        self.kr_idx = None

    def project(self, m_sf, cov_sf, direct, phi0):
        """Anchored phi minimising |g(phi) - m_sf|^2_{cov_sf^-1} + sum over direct observations (bollard)."""
        EC = self.EC
        W = np.linalg.pinv(0.5 * (cov_sf + cov_sf.T))
        phi = np.asarray(phi0, float).copy()
        for _ in range(12):
            _, g, J, _ = EC.anchored_to_scale_free(self.va, phi)
            r = m_sf - g
            H = J.T @ W @ J
            b = J.T @ W @ r
            for idx, vals, sds in direct:
                for i, y, s in zip(idx, vals, sds):
                    H[i, i] += 1.0 / s ** 2
                    b[i] += (y - phi[i]) / s ** 2
            step = np.linalg.solve(H + 1e-9 * np.eye(len(phi)) * np.trace(H) / len(phi), b)
            phi = phi + step
            if np.max(np.abs(step) / (np.abs(phi) + 1e-6)) < 1e-7:
                break
        return phi

    def prior_only(self, direct):
        """Prior + bollard (no motion data yet): linear Gaussian update in anchored coordinates."""
        card = self.cell.card
        mu, P = card.mu0.copy(), np.diag(1.0 / card.sd0 ** 2)
        b = P @ mu
        for idx, vals, sds in direct:
            for i, y, s in zip(idx, vals, sds):
                P[i, i] += 1.0 / s ** 2
                b[i] += y / s ** 2
        return np.linalg.solve(P, b)


def segments_log(segs, rng_seed):
    """One VehicleLog (pose + heading + gyro, normalised commands) from executed motion segments, concatenated on a
    log clock with GAP_S gaps; returns (log, intervals [(t0, t1)] of in-primitive samples)."""
    from ..data.schema import Stream, VehicleLog
    from ..tasks import DT_C
    from . import oe as OE
    dt = DT_C * (1 - 1e-9)                       # keeps sample spacing strictly below the 0.1-s gap threshold
    tc, uc, tp, pos, yaw, gyro, iv = [], [], [], [], [], [], []
    t = GAP_S
    n = segs[0]["cmds"].shape[1]
    first = True
    for k, s in enumerate(segs):
        rng = np.random.default_rng([int(rng_seed), 600, int(s["step"])])
        cm, xs, x0 = s["cmds"], s["xs"], s["x0"]
        L = len(cm)
        if first:                                # pre-roll at rest (masked out; sets the log span)
            tr = np.arange(0.0, t - 1e-9, dt)
            tp.append(tr); pos.append(np.tile(x0[:2], (len(tr), 1))); yaw.append(np.full(len(tr), x0[2]))
            gyro.append(np.zeros(len(tr))); tc.append(tr); uc.append(np.zeros((len(tr), n)))
            first = False
        tk = t + np.arange(L) * dt
        tc.append(tk); uc.append(cm)
        tc.append(np.array([t + L * dt])); uc.append(np.zeros((1, n)))
        ts = np.concatenate([[t], t + np.arange(1, L + 1) * dt])
        X = np.vstack([x0[None, :], xs])
        tp.append(ts); pos.append(X[:, :2]); yaw.append(X[:, 2]); gyro.append(X[:, 5])
        # sensor noise (own rng)
        pos[-1] = pos[-1] + POS_SD * rng.standard_normal(pos[-1].shape)
        yaw[-1] = yaw[-1] + YAW_SD * rng.standard_normal(len(ts))
        gyro[-1] = gyro[-1] + GYRO_SD * rng.standard_normal(len(ts))
        iv.append((t, t + L * dt))
        t = t + L * dt + GAP_S
    xe = segs[-1]["xs"][-1]
    tr = iv[-1][1] + dt + np.arange(0.0, GAP_S, dt)      # post-roll (masked out)
    tp.append(tr); pos.append(np.tile(xe[:2], (len(tr), 1))); yaw.append(np.full(len(tr), xe[2]))
    gyro.append(np.zeros(len(tr))); tc.append(tr); uc.append(np.zeros((len(tr), n)))
    tc, uc = np.concatenate(tc), np.vstack(uc)
    o = np.argsort(tc, kind="stable"); tc, uc = tc[o], uc[o]
    tp, pos, yaw, gyro = np.concatenate(tp), np.vstack(pos), np.concatenate(yaw), np.concatenate(gyro)
    o = np.argsort(tp, kind="stable"); tp, pos, yaw, gyro = tp[o], pos[o], yaw[o], gyro[o]
    z = np.zeros(len(tp))
    streams = dict(cmd=Stream(tc, {"u": uc}),
                   gt_pose=Stream(tp, {"pos": np.column_stack([pos, z]), "yaw": np.unwrap(yaw)}),
                   imu=Stream(tp, {"gyro": np.column_stack([z, z, gyro]), "acc": np.zeros((len(tp), 3))}))
    meta = dict(dataset="CORE-TTR design segments", run="", vehicle="rov", n_thrusters=n, cmd_kind="normalized",
                frames={"world": "arena"}, licence="sim", source="hydroid_research.est.core_ttr")
    log = OE.derive_nodvl_log(VehicleLog(meta, streams), pos_sd=0.0, yaw_sd=0.0, win=SG_WIN)
    log.streams["gt_pose"] = streams["gt_pose"]
    return log, iv


def _mask_fn(iv):
    a = np.array(iv)

    def m(t):
        t = np.asarray(t)
        k = np.searchsorted(a[:, 0], t, side="right") - 1
        ok = k >= 0
        kk = np.clip(k, 0, len(a) - 1)
        return ok & (t <= a[kk, 1])
    return m


def oe_fit(om, log, iv, prior=None):
    t0 = time.perf_counter()
    res = om.EC.estimate(log, om.struct, prior=prior or om.prior, method="oe", qualify=False, mask=_mask_fn(iv))
    return res, time.perf_counter() - t0


# ============================================================================= design cells
def run_design(c, out, max_steps=None):
    from ..design import run as R, baselines as BL
    from .design_adapter import CorePosterior, patched_design
    from ..design import primitives as PR, info as I
    cell = R.Cell("rov", ARENA, int(c["seed"]), source="gen", truth="F1b")
    cell.suite = list(SUITE)
    card, lib = cell.card, cell.lib
    name = c["design"]
    lo, hi = c.get("chunk", [0, 10 ** 6])       # OE fits for motion-count range [lo, hi] (parallel chunks)
    primary = lo == 0                            # the lo = 0 chunk also carries ls / ee and the prior-only steps
    tag = f"{name}_s{c['seed']}" + ("" if "chunk" not in c else f"_c{lo}")
    arm = BL.make_arm(name, cell.truth, card, c.get("h", H_FROZEN[name]))
    posts = {"ls": CorePosterior(card, "ls"), "ee": CorePosterior(card, "core")}
    own = "ls" if getattr(arm, "estimator", "core") == "ls" else "ee"
    lat = R.L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, R.FAM_ID["rov"], R.ARENA_ID[ARENA], R.ARM_ID.get(arm.name, __import__("zlib").crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=posts[own], v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    om = OEModel(cell)
    ck_path = os.path.join(out, f"oe_ckpt_{tag}.json")
    ck = json.load(open(ck_path)) if os.path.exists(ck_path) else {}
    with patched_design():
        arm.prepare(ctx)
        t = 0.0
        phis = {e: [posts[e].mean() if e != "oe" else (card.mu0.copy() if primary else None)] for e in EST}
        ts, prims, wall = [0.0], [""], {e: [] for e in EST}
        segs, direct = [], []
        oe_info = [dict(step=0, kind="prior")]
        last_oe = None
        k = 0
        while True:
            i = arm.choose(ctx, R.BUDGET - t)
            if i is None or (max_steps is not None and k >= max_steps):
                break
            k += 1
            pr = lib.prims[i]
            if pr.bollard:
                idx = I.kr_index(card)
                vals = [cell.truth.params["kr"][card.free_names[j][1]] * (1 + PR.BOLLARD_SD * rng.normal()) for j in idx]
                sds = [PR.BOLLARD_SD * abs(vv) for vv in vals]
                for e in ("ls", "ee"):
                    w0 = time.perf_counter()
                    posts[e].add_direct(idx, vals, sds)
                    wall[e].append(time.perf_counter() - w0)
                direct.append((list(idx), list(vals), list(sds)))
                used, new_motion = I.bollard_cost(card), False
            else:
                st = pr.extra.get("start", np.zeros(2))
                ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
                for e in ("ls", "ee"):
                    w0 = time.perf_counter()
                    R.arm_credit(dict(ctx, post=posts[e]), pr.cmds, ex)
                    wall[e].append(time.perf_counter() - w0)
                xs = ex["xs"]
                segs.append(dict(step=k, cmds=np.asarray(pr.cmds, float), xs=xs, x0=np.asarray(ex["x0"], float),
                                 nu=np.asarray(ex["nu"], float)))   # Case P velocity (OE-SS)
                spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
                used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
                        PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
                new_motion = True
            t += lat + used
            ts.append(t); prims.append(pr.label)
            print(f"step {k} t={t:.0f} {pr.label} motion={new_motion}", flush=True)
            for e in ("ls", "ee"):
                phis[e].append(posts[e].mean())
            # ---- OE
            m = len(segs)
            if not (lo <= m <= hi):
                phis["oe"].append(None)
                if m > hi and not primary:
                    break
                continue
            if not segs:
                phis["oe"].append(om.prior_only(direct))
                oe_info.append(dict(step=k, kind="prior+bollard"))
                continue
            key = str(k)
            if new_motion or last_oe is None:
                if key in ck:
                    m_sf, cov_sf, w_s, info = np.array(ck[key]["m"]), np.array(ck[key]["cov"]), ck[key]["wall"], ck[key]["info"]
                else:
                    log, iv = segments_log(segs, cell.seed)
                    try:
                        res, w_s = oe_fit(om, log, iv)
                        m_sf, cov_sf = res.mean, res.covs["fim"]
                        info = dict(chosen=res.starts["chosen"], nll=res.starts["nll"], quality=res.quality,
                                    delay_s=res.input.get("delay_s"), tau_s=res.input.get("tau_s"))
                    except Exception as exn:          # noqa: BLE001  (pre-registered: carry the previous estimate)
                        if last_oe is None:
                            m_sf, cov_sf = om.prior.mean, om.prior.cov
                        else:
                            m_sf, cov_sf = last_oe
                        w_s, info = float("nan"), dict(error=repr(exn)[:300])
                    ck[key] = dict(m=np.asarray(m_sf).tolist(), cov=np.asarray(cov_sf).tolist(), wall=w_s,
                                   info=_jsonable(info))
                    json.dump(ck, open(ck_path, "w"))
                last_oe = (m_sf, cov_sf)
                wall["oe"].append(w_s)
                oe_info.append(dict(step=k, kind="oe", wall_s=w_s, **_jsonable(info)))
                print(f"  oe wall {w_s:.1f}s {info.get('chosen', info.get('error'))}", flush=True)
            else:
                oe_info.append(dict(step=k, kind="reproject (bollard only)"))
            phis["oe"].append(om.project(last_oe[0], last_oe[1], direct, phis["ee"][-1]))
    # ---- regret at every completion, all estimators in one batch
    n = len(ts)
    use = {e: [j for j in range(n) if phis[e][j] is not None and (primary or e == "oe")] for e in EST}
    allp = [phis[e][j] for e in EST for j in use[e]]
    w0 = time.perf_counter()
    reg = R.regret_q1(cell, allp, tasks=tuple(SUITE), recipes=RECIPES) if allp else {}   # empty: chunk had no work
    w_reg = time.perf_counter() - w0
    regret, perr, q = {}, {}, 0
    for e in EST:
        regret[e], perr[e] = [], []
        for j in use[e]:
            regret[e].append(dict(t=float(ts[j]), k=j, prim=prims[j], lqr=float(reg["lqr"][q]),
                                  lqr_signed=float(reg["lqr_signed"][q]), lqr_clipfrac=float(reg["lqr_clipfrac"][q])))
            perr[e].append(float(np.sqrt(np.mean(((np.asarray(phis[e][j]) - cell.phi_star) / card.sd0) ** 2))))
            q += 1
    if not primary:
        wall["ls"], wall["ee"] = [], []
    res = dict(mode="design", chunk=[lo, hi], primary=primary, n_steps_total=n - 1, ts=ts, design=name, seed=int(c["seed"]), h=c.get("h", H_FROZEN[name]), truth="F1b", arena=ARENA,
               suite=list(SUITE), recipes=list(RECIPES), regret=regret, perr=perr,
               phis={e: [None if p is None else np.asarray(p).tolist() for p in phis[e]] for e in EST}, wall_update_s=wall, oe_info=oe_info,
               wall_regret_s=w_reg, sensors=dict(pos_sd=POS_SD, yaw_sd=YAW_SD, gyro_sd=GYRO_SD),
               phi_star_regret=None)
    json.dump(_jsonable(res), open(os.path.join(out, f"design_{tag}.json"), "w"))
    fin = {e: regret[e][-1]["lqr"] for e in EST if regret[e]}
    return {f"final_{e}": fin[e] for e in fin} | {"n_steps": float(n - 1),
                                                    "oe_wall_mean": float(np.nanmean(wall["oe"])) if wall["oe"] else 0.0}


# ============================================================================= log pathway cells
def run_log(c, out):
    from ..design import run as R, baselines as BL
    from ..design import primitives as PR
    from .. import truth as TR
    from . import logsim as LS
    cell = R.Cell("rov", ARENA, int(c["seed"]), source="gen", truth="F1b")
    cell.suite = list(SUITE)
    card, lib = cell.card, cell.lib
    tag = f"logpath_s{c['seed']}"
    om = OEModel(cell)
    # 1. the mission log (existing data: no water time), open-water F1b truth of this seed's vehicle
    tro = TR.factory("F1b", cell.truth)
    log, _ = LS.simulate(cell.truth, LOG_PROFILE, "med", seed=int(c["seed"]) + 70000, T=LOG_T, defects=True,
                         truth=tro)
    w0 = time.perf_counter()
    r0 = om.EC.estimate(log, om.struct, prior=om.prior, method="oe", qualify=True)
    w_log = time.perf_counter() - w0
    m0, c0 = r0.mean, r0.covs["fim"]
    phis, ts, prims, info = [], [], [], []
    phi0 = om.project(m0, c0, [], card.mu0)
    phis.append(phi0); ts.append(0.0); prims.append("mission log (mined)")
    info.append(dict(step=0, wall_s=w_log, chosen=r0.starts["chosen"], quality=_jsonable(r0.quality),
                     qualification=_jsonable(r0.qualification)))
    # 2. completion manoeuvre: protocol_ls sequence without bollard pulls, truncated at COMPLETION_S
    arm = BL.make_arm("protocol_ls", cell.truth, card, H_FROZEN["protocol_ls"])
    ctx = dict(card=card, lib=lib, post=None, v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[0.0],
               latency=0.0, w_params=cell.w_params, cell=cell)
    arm.prepare(ctx)
    rng = np.random.default_rng([int(c["seed"]), 1, 1, 7001])
    from .logsim import phi_np  # noqa: F401  (import check)
    from . import core as EC
    prior2 = EC.GaussianPrior(om.names, m0, cov=r0.covs["sandwich"] if np.all(np.isfinite(r0.covs["sandwich"])) else c0)
    t, segs, k = 0.0, [], 0
    for i in arm.seq:
        pr = lib.prims[i]
        if pr.bollard or not cell.prior_pred[0.0]["ok"][i]:
            continue
        st = pr.extra.get("start", np.zeros(2))
        ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
        xs = ex["xs"]
        spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
        used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
                PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
        if t + used > COMPLETION_S + 1e-9:
            break
        k += 1
        t += used
        segs.append(dict(step=k, cmds=np.asarray(pr.cmds, float), xs=xs, x0=np.asarray(ex["x0"], float)))
        lg, iv = segments_log(segs, int(c["seed"]) + 50000)
        try:
            res, w_s = oe_fit(om, lg, iv, prior=prior2)
            m, cv = res.mean, res.covs["fim"]
            inf = dict(chosen=res.starts["chosen"], quality=_jsonable(res.quality))
        except Exception as exn:                       # noqa: BLE001
            m, cv, w_s, inf = m0, c0, float("nan"), dict(error=repr(exn)[:300])
        phis.append(om.project(m, cv, [], phis[-1])); ts.append(t); prims.append(pr.label)
        info.append(dict(step=k, wall_s=w_s, **inf))
    reg = R.regret_q1(cell, phis, tasks=tuple(SUITE), recipes=RECIPES)
    regret = [dict(t=float(ts[j]), k=j, prim=prims[j], lqr=float(reg["lqr"][j]), lqr_signed=float(reg["lqr_signed"][j]),
                   lqr_clipfrac=float(reg["lqr_clipfrac"][j])) for j in range(len(ts))]
    res = dict(mode="log", seed=int(c["seed"]), truth="F1b", profile=LOG_PROFILE, log_T=LOG_T, completion_s=COMPLETION_S,
               regret=regret, oe_info=info, phis=[np.asarray(p).tolist() for p in phis],
               perr=[float(np.sqrt(np.mean(((np.asarray(p) - cell.phi_star) / card.sd0) ** 2))) for p in phis])
    json.dump(_jsonable(res), open(os.path.join(out, f"{tag}.json"), "w"))
    return dict(regret_log=regret[0]["lqr"], regret_final=regret[-1]["lqr"], n_completion=float(k), wall_log=w_log)


# ============================================================================= analysis (analysis_plan_coreTTR.json)
EPS = (0.05, 0.1, 0.2)
B = 900.0


def _boot(fn, n, Bn=4000, seed=7):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(Bn)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def _ttr(rr, e):
    for r in rr:
        if r["t"] > B + 1e-9:
            break
        if r["lqr"] <= e:
            return r["t"]
    return np.inf


def _at(rr, t):
    return [r for r in rr if r["t"] <= t + 1e-9][-1]["lqr"]


def _drift(rr, e):
    """None if never ready; else True iff after first readiness regret > 1.5 e on >= 2 consecutive checkpoints."""
    rr = [r for r in rr if r["t"] <= B + 1e-9]
    k0 = next((i for i, r in enumerate(rr) if r["lqr"] <= e), None)
    if k0 is None:
        return None
    run = 0
    for r in rr[k0 + 1:]:
        run = run + 1 if r["lqr"] > 1.5 * e else 0
        if run >= 2:
            return True
    return False


def analyze(results_dir, exp):
    import glob
    runs, logs = {}, {}
    parts = {}
    for f in glob.glob(os.path.join(results_dir, "**", "design_*.json"), recursive=True):
        d = json.load(open(f))
        parts.setdefault((d["design"], d["seed"]), []).append(d)
    incomplete = []
    for key, ps in parts.items():                 # merge OE chunks into the primary (lo = 0) record
        prim = [p for p in ps if p.get("primary", True)]
        if not prim:
            incomplete.append([*key, "no primary chunk"])
            continue
        d = prim[0]
        oe = {r["k"]: (r, pe) for p in ps for r, pe in zip(p["regret"]["oe"], p["perr"]["oe"])}
        n = d.get("n_steps_total", len(d["regret"]["ls"]) - 1)
        if sorted(oe) != list(range(n + 1)):
            incomplete.append([*key, f"oe steps {len(oe)}/{n + 1}"])
            continue
        d["regret"]["oe"] = [oe[k][0] for k in range(n + 1)]
        d["perr"]["oe"] = [oe[k][1] for k in range(n + 1)]
        d["wall_update_s"]["oe"] = [w for p in ps for w in p["wall_update_s"]["oe"]]
        d["oe_info"] = [o for p in ps for o in p["oe_info"] if o.get("kind") == "oe" or p is d]
        runs[key] = d
    for f in glob.glob(os.path.join(results_dir, "**", "logpath_*.json"), recursive=True):
        d = json.load(open(f))
        logs[d["seed"]] = d
    rm = lambda x: np.maximum(np.minimum(np.asarray(x, float), B), 1.0)
    out = dict(n_runs=len(runs), n_log=len(logs), incomplete=incomplete, per={}, ratios={}, drift={}, wall={}, km={})
    rows = []
    for D in DESIGNS:
        ss = sorted(s for (d, s) in runs if d == D)
        if not ss:
            continue
        out["per"][D] = {}
        for E in EST:
            rr = {s: runs[(D, s)]["regret"][E] for s in ss}
            dd = dict(n=len(ss))
            for e in EPS:
                T = np.array([_ttr(rr[s], e) for s in ss])
                dd[f"eps{e}"] = dict(rmst=float(rm(T).mean()), ci=_boot(lambda ii: rm(T)[ii].mean(), len(T)),
                                     frac_ready=float(np.mean(np.isfinite(T))))
                out["km"].setdefault(D, {}).setdefault(E, {})[str(e)] = [float(np.mean(T <= t)) for t in np.arange(0, B + 1, 30.0)]
                dr = [_drift(rr[s], e) for s in ss]
                rd = [x for x in dr if x is not None]
                out["drift"].setdefault(D, {}).setdefault(E, {})[str(e)] = dict(n_ready=len(rd), n_drift=int(sum(rd)))
                for s, t_ in zip(ss, T):
                    rows.append(dict(design=D, estimator=E, seed=s, eps=e, ttr=float(t_) if np.isfinite(t_) else None))
            for t in (300.0, 600.0, 900.0):
                x = np.array([_at(rr[s], t) for s in ss])
                dd[f"regret{int(t)}"] = dict(mean=float(x.mean()), median=float(np.median(x)),
                                             ci=_boot(lambda ii: x[ii].mean(), len(x)))
            pe = np.array([runs[(D, s)]["perr"][E][[i for i, r in enumerate(rr[s]) if r["t"] <= B + 1e-9][-1]] for s in ss])
            dd["perr900_median"] = float(np.median(pe))
            w = np.concatenate([np.asarray(runs[(D, s)]["wall_update_s"][E], float) for s in ss]) if ss else np.zeros(0)
            w = w[np.isfinite(w)]
            out["wall"].setdefault(D, {})[E] = dict(n=int(len(w)), median=float(np.median(w)) if len(w) else None,
                                                    p90=float(np.percentile(w, 90)) if len(w) else None,
                                                    mean=float(np.mean(w)) if len(w) else None,
                                                    per_run_total_mean=float(np.mean([np.nansum(runs[(D, s)]["wall_update_s"][E]) for s in ss])))
            nfail = sum(1 for s in ss for o in runs[(D, s)]["oe_info"] if "error" in o) if E == "oe" else 0
            dd["oe_failures"] = nfail
            out["per"][D][E] = dd
        for num, den in (("ls", "oe"), ("ls", "ee"), ("ee", "oe")):
            for e in EPS:
                Tn = rm([_ttr(runs[(D, s)]["regret"][num], e) for s in ss])
                Td = rm([_ttr(runs[(D, s)]["regret"][den], e) for s in ss])
                res = dict(ratio=float(Tn.mean() / Td.mean()), ci=_boot(lambda ii: Tn[ii].mean() / Td[ii].mean(), len(ss)),
                           cens=[float(np.mean(Tn >= B)), float(np.mean(Td >= B))],
                           censoring_dominated=bool(np.mean(Tn >= B) > 0.5 and np.mean(Td >= B) > 0.5))
                for t in (300.0, 600.0, 900.0):
                    xn = np.array([_at(runs[(D, s)]["regret"][num], t) for s in ss])
                    xd = np.array([_at(runs[(D, s)]["regret"][den], t) for s in ss])
                    res[f"regret_ratio{int(t)}"] = dict(ratio=float((xn.mean() + 1e-9) / (xd.mean() + 1e-9)),
                                                        ci=_boot(lambda ii: (xn[ii].mean() + 1e-9) / (xd[ii].mean() + 1e-9), len(ss)))
                out["ratios"][f"{D}:{num}/{den}@{e}"] = res
    pr = out["ratios"].get("protocol_ls:ls/oe@0.1")
    if pr:
        out["primary"] = dict(pr, rule="PASS iff point >= 1.2; confirmed iff CI lower >= 1.2; negative if point < 1.1",
                              verdict=("PASS-confirmed" if pr["ci"][0] >= 1.2 else "PASS" if pr["ratio"] >= 1.2
                                       else "NEGATIVE" if pr["ratio"] < 1.1 else "INCONCLUSIVE"))
    if logs:
        ls_ = sorted(logs)
        lp = {}
        for e in EPS:
            Tl = np.array([_ttr(logs[s]["regret"], e) for s in ls_])
            r0 = np.array([logs[s]["regret"][0]["lqr"] <= e for s in ls_])
            d = dict(frac_ready_log_only=float(r0.mean()), frac_ready_after_completion=float(np.mean(np.isfinite(Tl))),
                     rmst=float(rm(Tl).mean()))
            for D, E in (("protocol_ls", "ls"), ("protocol_ls", "oe"), ("protocol_ls", "ee")):
                sp = [s for s in ls_ if (D, s) in runs]
                if not sp:
                    continue
                Ts = rm([_ttr(runs[(D, s)]["regret"][E], e) for s in sp])
                Tl2 = rm([_ttr(logs[s]["regret"], e) for s in sp])
                d[f"ratio_scratch_{E}_over_log"] = dict(ratio=float(Ts.mean() / Tl2.mean()),
                                                         ci=_boot(lambda ii: Ts[ii].mean() / Tl2[ii].mean(), len(sp)))
            lp[f"eps{e}"] = d
        x0 = np.array([logs[s]["regret"][0]["lqr"] for s in ls_])
        xf = np.array([logs[s]["regret"][-1]["lqr"] for s in ls_])
        lp["regret_log_only"] = dict(mean=float(x0.mean()), median=float(np.median(x0)), ci=_boot(lambda ii: x0[ii].mean(), len(x0)))
        lp["regret_after_completion"] = dict(mean=float(xf.mean()), median=float(np.median(xf)), ci=_boot(lambda ii: xf[ii].mean(), len(xf)))
        sc = np.array([_at(runs[("protocol_ls", s)]["regret"]["oe"], COMPLETION_S) for s in ls_ if ("protocol_ls", s) in runs])
        lp["scratch_protocol_oe_regret_at_120s_mean"] = float(sc.mean()) if len(sc) else None
        lp["n"] = len(ls_)
        lp["oe_wall_log_s_median"] = float(np.median([logs[s]["oe_info"][0]["wall_s"] for s in ls_]))
        out["log_pathway"] = lp
    os.makedirs(exp, exist_ok=True)
    json.dump(_jsonable(out), open(os.path.join(exp, "results.json"), "w"), indent=1)
    import csv
    with open(os.path.join(exp, "ttr_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(exp, "regret_runs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pathway", "design", "estimator", "seed", "k", "t", "prim", "lqr", "lqr_signed", "lqr_clipfrac"])
        for (D, s), d in sorted(runs.items()):
            for E in EST:
                for r in d["regret"][E]:
                    w.writerow(["design", D, E, s, r["k"], r["t"], r["prim"], r["lqr"], r["lqr_signed"], r["lqr_clipfrac"]])
        for s, d in sorted(logs.items()):
            for r in d["regret"]:
                w.writerow(["log", "logpath", "oe", s, r["k"], r["t"], r["prim"], r["lqr"], r["lqr_signed"], r["lqr_clipfrac"]])
    return out


# ============================================================================= cells / runner / pilot
def make_cells(out, seeds, with_log=True):
    cells = []
    for s in seeds:
        for d in DESIGNS:
            for ch in CHUNKS[d]:
                units = sum(range(max(ch[0], 1), min(ch[1], 18 if d == "protocol_ls" else 28) + 1))        # ~65 s per motion segment per refit
                cells.append(dict(mode="design", design=d, seed=s, h=H_FROZEN[d], chunk=list(ch), est=int(400 + 65 * units)))
    if with_log:
        cells += [dict(mode="log", seed=s, est=1200) for s in seeds]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def submit(cells_path, campaign, est, mem_gb, purpose, go=False):
    """As hydroid_research.design.q2f1b.submit, runner hydroid_research.est.core_ttr (needs.mem_gb + per-cell est_seconds)."""
    from hydroid_research.cluster import submit as S
    S.main(["--runner", "hydroid_research.est.core_ttr", "--cells", cells_path, "--campaign", campaign, "--est", str(est),
            "--rented-only", "--purpose", purpose, "--dry-run"])
    base = os.path.join(S.ROOT, campaign)
    jp = os.path.join(base, "jobs.json")
    J = json.load(open(jp))
    cells = json.load(open(cells_path))
    for j in J["jobs"]:
        j["needs"]["mem_gb"] = 1.0 if j["job_id"].endswith(".canary") else float(mem_gb)
        if not j["job_id"].endswith(".canary"):
            c = cells[int(j["job_id"].rsplit(".", 1)[1])]
            if "est" in c:
                j["est_seconds"] = int(c["est"])
            if c["mode"] == "design":
                art = f"design_{c['design']}_s{c['seed']}_c{c['chunk'][0]}.json"
                mets = ["wall_s", "n_steps"]
            else:
                art, mets = f"logpath_s{c['seed']}.json", ["wall_s", "regret_log", "regret_final"]
            j["expect"] = dict(owner="hydroid-core-ttr", metrics=mets,          # artifact names are not matchable
                                                                                # by bare file name (corettr-3 trip)
                               stop="design executed to the 900-s budget and every OE refit of the chunk done "
                                    "(log: mission log + 120-s completion)")
    json.dump(J, open(jp, "w"), indent=1)
    print(f"{len(J['jobs'])} jobs, needs.mem_gb={mem_gb} -> {jp}")
    if not go:
        print("dry run (no --go)")
        return 0
    meta = json.load(open(os.path.join(base, "campaign.json")))
    name = "hydroid_" + campaign.replace("-", "_").replace(".", "_")
    r = S.sh([S.RESEARCH, "bundle", "push", "-p", S.PROJECT, name, meta["push"], meta["push_sha"]], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = S.sh([S.RESEARCH, "submit", "-p", S.PROJECT, jp], timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in out.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{out[-2000:]}")
    print(out[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from ..design.cluster_runner import _threads
    _threads()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = (run_design if c["mode"] == "design" else run_log)(c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def cli():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("cells"); p.add_argument("--out", required=True); p.add_argument("--no-log", action="store_true")
    p = sp.add_parser("pilot"); p.add_argument("--design", default="protocol_ls"); p.add_argument("--seed", type=int, default=600)
    p.add_argument("--max-steps", type=int, default=3); p.add_argument("--out", default="/tmp/corettr_pilot")
    p.add_argument("--log", action="store_true")
    p = sp.add_parser("submit"); p.add_argument("--cells", required=True); p.add_argument("--campaign", required=True)
    p.add_argument("--est", type=int, default=3600); p.add_argument("--mem-gb", type=float, default=3.0)
    p.add_argument("--purpose", required=True); p.add_argument("--go", action="store_true")
    p = sp.add_parser("analyze"); p.add_argument("--results", required=True); p.add_argument("--exp", required=True)
    a = ap.parse_args()
    if a.cmd == "cells":
        print(make_cells(a.out, SEEDS, not a.no_log))
    elif a.cmd == "submit":
        submit(a.cells, a.campaign, a.est, a.mem_gb, a.purpose, a.go)
    elif a.cmd == "analyze":
        o = analyze(a.results, a.exp)
        print(json.dumps(o.get("primary"), indent=1))
    elif a.cmd == "pilot":
        os.makedirs(a.out, exist_ok=True)
        t0 = time.time()
        if a.log:
            print(run_log(dict(seed=a.seed), a.out), time.time() - t0)
        else:
            print(run_design(dict(design=a.design, seed=a.seed), a.out, max_steps=a.max_steps), time.time() - t0)


if __name__ == "__main__":
    import sys
    if "--job" in sys.argv:              # cluster launcher (hydroid_research.cluster.launch runs the module as __main__)
        main()
    else:
        cli()
