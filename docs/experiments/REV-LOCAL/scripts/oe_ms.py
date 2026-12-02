"""REV-LOCAL task 5: EST-OE rov item-1 logs, OE single start (EST-OE: EE w25 init) vs multi-start selected by the
noise-aware -2 log-likelihood (est.core.oe_nll, the est.core multi-start criterion).

Start sets: "single" = EE (pose-derived, SG w25) [EST-OE]; "ms_blind" = EE w11/w25/w51 + 3 log-normal jitters
(sd 0.3, fixed rng) of the EE w25 start (no truth information); "ms_core_auto" = est.core's default start set without a
prior = EE + template nominal (in logsim the template IS the truth family nominal -> oracle-informed; reported only).

  python oe_ms.py --seeds 311 411 ... --out raw/oe_ms.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/hydroid"))


def run(seed, out):
    from hydroid import fit as FIT, planar as P
    from hydroid.est import logsim as LS, mine as MN, oe as OE, oe_runner as RUN, qualify as Q
    from hydroid.est.core import oe_nll
    vn = "rov"
    profiles = [("transit", "intermediate"), ("station", "intermediate"), ("lawnmower", "intermediate"),
                ("manual", "novice"), ("manual", "intermediate"), ("manual", "expert")]
    pi = (seed // 100) % 10
    prof, sk = profiles[pi]
    v = P.FAMILIES[vn]()
    spec = MN.make_spec(v, db=LS.DEADBAND[vn])
    po, _ = FIT.fit_oracle(v)
    ps = MN.oracle_phi(v, spec, po)
    _, hold = LS.simulate(v, "manual", "high", seed=999, T=300.0, skill="expert", defects=False, disturbance=0.0)
    tmap = LS.QuadMap(LS.DEADBAND[vn])
    o = OE.from_mine_spec(spec)
    log, tr = LS.simulate(v, prof, "med", seed=seed, T=400.0, skill=sk)
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    keep = {}
    for win in (11, 25, 51):
        lnd, repn, fn = RUN.ee_pos_fit(log, spec, tmap, t, seed, win)
        wn = repn.sample_weights(t) * fn["ok"]
        wcln = np.zeros(len(t))
        for s_ in repn.segments:
            if "closed_loop" in s_["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s_["reasons"]):
                wcln[(t >= s_["t0"]) & (t < s_["t1"])] = 1.0
        pc = not ((wn > 0).sum() > 10 * spec.p)
        fp = MN.fit_rows(spec, fn, np.maximum(wn, wcln * fn["ok"]) if pc else wn)
        keep[win] = (lnd, repn, fn, fp, pc)
    lnd, repn, fn, fp, pc = keep[25]
    tg = np.arange(lnd.t_span[0] + 2, lnd.t_span[1] - 2, 0.025)
    wgt = repn.sample_weights(tg)
    if pc:
        for s_ in repn.segments:
            if "closed_loop" in s_["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s_["reasons"]):
                wgt[(tg >= s_["t0"]) & (tg < s_["t1"])] = 1.0
    d = OE.oe_data_logsim(lnd, spec, repn, fn["lag"], weights=wgt)
    nz = OE.Noise(sw=np.maximum(np.array(fp["sigma"]) * 0.5, 1e-3))
    rng = np.random.default_rng([seed, 4242])
    starts = [("ee_w25", fp["phi"]), ("ee_w11", keep[11][3]["phi"]), ("ee_w51", keep[51][3]["phi"])]
    starts += [(f"jit{i}", np.asarray(fp["phi"]) * np.exp(0.3 * rng.normal(size=len(fp["phi"])))) for i in range(3)]
    starts += [("nominal_oracle", ps)]
    fits = {}
    for lab, ph0 in starts:
        t0 = time.time()
        nz_ = OE.Noise(nz.meas.copy(), nz.cont.copy(), nz.rho.copy(), nz.sw.copy())
        try:
            r = OE.fit_oe(d, o, np.asarray(ph0, float), noise=nz_)
            ev = RUN.evaluate(spec, r["phi"], ps, hold)
            fits[lab] = dict(nll=oe_nll(r), cost=float(r["cost"]), phi_med=ev["phi_med"], ms_mean=ev["ms_mean"],
                             os_mean=ev["os_mean"], wall_s=time.time() - t0)
        except Exception as ex:                                # noqa: BLE001
            fits[lab] = dict(nll=np.inf, error=repr(ex), wall_s=time.time() - t0)
        print(seed, lab, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fits[lab].items()}, flush=True)
    pick = lambda labs: min(labs, key=lambda l: fits[l]["nll"])
    blind = pick(["ee_w25", "ee_w11", "ee_w51", "jit0", "jit1", "jit2"])
    auto = pick(["ee_w25", "nominal_oracle"])
    rec = dict(seed=seed, profile=prof, skill=sk, fits=fits, single=fits["ee_w25"], ms_blind_choice=blind,
               ms_blind=fits[blind], ms_core_auto_choice=auto, ms_core_auto=fits[auto])
    with open(out, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for s in a.seeds:
        run(s, a.out)


if __name__ == "__main__":
    main()
