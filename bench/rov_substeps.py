"""BlueROV2 6-DOF PEM before/after the coupling-aware substeps (M-h): the world figure-8 session of bench.cloe_world
(seed 1: the case where the PEM card sat at the Heun stability edge, M_X 1.08 kg, D2_X 109 at 4 fixed substeps).

    .venv/bin/python -m bench.rov_substeps --impl hydroid.est.pem --seed 1        # coupled substeps (after)
    --impl <module>: any pem.py variant, e.g. a copy of an older pem.py saved as hydroid/est/_pem_old.py (before;
    the 12-06 comparison used 228df0d's pem.py)

Scores (bench reads truth): open-loop 2/5 s free runs from the TRUE state on the held-out session (seed 2), with the
bench.m1 RK4 scorer (no substeps: a stiff card can blow it up) and with pem.simulate (coupled substeps); parameter
recovery vs the world plant (raw and scale-free, bench.cloe_world.recovery).
"""
from __future__ import annotations

import argparse
import importlib
import json
import pickle
import time
from pathlib import Path

import numpy as np


class _PemSim:
    """bench.m1 model interface over pem.simulate (coupled substeps)."""

    def __init__(self, card, spec):
        from hydroid.est import pem as PEM
        self.card, self.spec, self.PEM = card, spec, PEM
        self.dofs = card.layout.dofs

    def simulate(self, a, dt, eta0, nu0, hold_until=0):
        ix = list(self.dofs)
        E, U = self.PEM.simulate(self.card, self.spec, a, dt, np.asarray(eta0, float)[ix], np.asarray(nu0, float)[ix],
                                 hold_until=hold_until)
        E6 = np.zeros((len(E), 6))
        E6[:, ix] = E
        return E6, U


def main(argv=None):
    from bench import cloe_world as CW
    from bench import m1 as M1
    from bench import m1_model as MM
    from hydroid.est import pem as NEW
    ap = argparse.ArgumentParser()
    ap.add_argument('--impl', default='hydroid.est.pem')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--scen', default='fig8')
    a = ap.parse_args(argv)
    PEM = importlib.import_module(a.impl)
    wname, mname = CW.SCEN[a.scen]
    log, hidden, task = CW.session(wname, a.seed)
    spec = task['public']['description']
    public = M1.public_info(M1.SCENARIOS[mname](a.seed))
    t0 = time.time()
    ph = M1._ee_fit(log, spec).physical()
    lo, hi = log.span()
    cfg = CW.PEM_CFG
    t1 = time.time()
    fp = PEM.fit(log, spec, [(lo + 3.0, hi - 0.5)], pose_stream='odom', r_imu=public['imu_lever'], theta0=ph,
                 maxiter=cfg['maxiter'], dt=0.02, chunk_s=20.0, multistep=dict(h=cfg['h']), rounds=cfg['rounds'],
                 maxiter_noise=cfg['maxiter_noise'], verbose=True)
    fit_s = time.time() - t1
    card = fp.card
    L, th = card.layout, np.asarray(card.theta, float)
    tag = a.impl.split('.')[-1]
    out = dict(impl=a.impl, seed=a.seed, scen=a.scen, fit_s=round(fit_s, 1), ee_s=round(t1 - t0, 1),
               message=fp.message, info={k: card.info.get(k) for k in ('ok', 'warnings', 'nsub', 'message')},
               nsub_log=(card.info.get('timing') or {}).get('nsub'),
               stiff_rate=float(NEW.stiff_rate(L, th)), need_nsub_40ms=int(NEW.stiff_nsub(L, th, 0.04, cap=999)),
               lm=[{k: v for k, v in i.items() if k in ('iters', 'n_jac', 'n_val', 'message', 'cost')}
                   for i in (card.info.get('timing') or {}).get('lm', [])])
    _, hid_f, _ = CW.session(wname, a.seed)
    tp = CW.truth_params(hid_f, L.dofs)
    rec = CW.recovery(card, tp, L.dofs)
    out.update(rec_raw=rec['mean_abs_raw'], rec_sf=rec['mean_abs_scale_free'], params=rec['params'], truth=tp)
    log_h, hid_h, _ = CW.session(wname, CW.HELD)
    for name, m in (('rk4_scorer', MM.from_card(card, spec, name='pem')), ('pem_simulate', _PemSim(card, spec))):
        try:
            e = M1.prediction_error(m, log_h, hid_h, horizons=(2.0, 5.0))
            out[f'heldout_{name}'] = {k: (None if not np.isfinite(v) else round(float(v), 3)) for k, v in e.items()
                                      if isinstance(v, (float, np.floating))}
        except Exception as ex:                                       # noqa: BLE001
            out[f'heldout_{name}'] = f'error: {ex}'
    Path('results').mkdir(exist_ok=True)
    Path(f'results/rov_substeps_{tag}_s{a.seed}.json').write_text(json.dumps(out, indent=1, default=float))
    Path(f'results/rov_substeps_{tag}_s{a.seed}.card.pkl').write_bytes(pickle.dumps(card))
    print(json.dumps(out, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()
