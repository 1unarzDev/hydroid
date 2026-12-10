"""Warm PEM refit (the poolside path, SYSTEM §5 budget): the previous card's heading-bias decision is kept (its noise
intensities carry, no filter-stage refit); with hydroid.api's poolside options trial cards are capped at its substeps x
WARM_NSUB_GROWTH and the LM gets WARM_LM iterations. Without them a warm refit has no cap."""
import numpy as np

from test_pem import _synthetic_log


def test_warm_refit_keeps_structure_caps_substeps_and_budget():
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    th = truth.theta.copy()
    L = truth.layout
    th[L.sl['logM']] += np.log(1.3)
    th[L.sl['logD2']] += np.log(0.6)
    log, _ = _synthetic_log(SX.Card(L, th), sp, T=80.0, seed=4)
    kw = dict(use_imu=False, maxiter_noise=10, multistep=dict(h=4.0), chunk_s=20.0)
    f = pem.fit(log, sp, [(0.5, 50.0)], yaw_bias=False, **kw)
    t = f.card.info['timing']
    assert t['maxiter_lm'] == 40 and t['nsub_cap'] == pem.NSUB_CAP           # cold fit: unchanged
    w = pem.fit(log, sp, [(0.5, 79.5)], theta0=f.card, maxiter_lm=pem.WARM_LM, nsub_growth=pem.WARM_NSUB_GROWTH,
                **kw)                                                          # yaw_bias left to the default
    t = w.card.info['timing']
    assert w.card.info['yaw_bias']['on'] is False and not t['refit_noise']
    assert t['maxiter_lm'] == pem.WARM_LM and sum(r['iters'] for r in t['lm']) <= pem.WARM_LM
    nf = f.card.info['nsub']
    want = next(b for b in pem.NSUB_BUCKETS if b >= pem.WARM_NSUB_GROWTH * max(nf['free_run'], nf['filter']))
    assert t['nsub_cap'] >= want and t['nsub_cap'] < pem.NSUB_CAP
    assert w.card.info['nsub']['free_run'] <= t['nsub_cap']
    w0 = pem.fit(log, sp, [(0.5, 79.5)], theta0=f.card, **kw)                  # no poolside options: old limits
    assert w0.card.info['timing']['maxiter_lm'] == 40 and w0.card.info['timing']['nsub_cap'] == pem.NSUB_CAP
    # a trial card past the cap is infeasible for the Model (the LM damps the step instead of raising the substeps)
    m, Lw = w.model, w.card.layout
    m.nsub_cap = max(m.nsub, m.nsub_ms)
    for k in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        stiff = np.array(w.card.theta, float)
        stiff[Lw.sl['logD1']] += np.log(k)
        if m.nsub_cap < max(m.need_nsub(stiff)) <= pem.NSUB_CAP:
            break
    assert m.nsub_cap < max(m.need_nsub(stiff)) <= pem.NSUB_CAP
    assert m.with_nsub(stiff) is None
