"""Can the product estimator see the FL derate (an injected fault the dock controller ignores) when its data are
homogeneous? Diagnostic only: the scorer splits the fit sessions' dock trials by the (scorer-only) derate_fl_1 flag
and fits each group with the unchanged product path; the fit itself never sees the flag. If the FL gain ratio between
the groups is near 0.65 the fault is identifiable and only per-segment parameters / fault detection are missing.

    .venv/bin/python -m bench.boat_derate_check
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

from bench.boat_heldout import CACHE, FIT_SESSIONS
from hydroid.est import dataset as D, fit as F
from lab.data import owner_boat as B


EVERY = 2          # every 2nd trial of each group (memory: ~5 KB per sample in the product fit)


def _job(derate):
    logs, cfgs = [], set()
    for s in FIT_SESSIONS:
        rows = [r for r in B.trials(s, ('dock',)) if abs(float(r['derate_fl_1']) - derate) < 1e-6]
        for r in rows[::EVERY]:
            lg = B.load_trial(s, r).log
            logs.append(lg)
            cfgs.add(lg.meta['config_id'])
    f = F.fit(D.build(B.concat(logs)), B.spec(sorted(cfgs)), actuator='thrusters')
    s = f.sol
    return derate, dict(n_trials=len(logs), delay=f.delay, lag=f.lag,
                        gains={n: [round(s[n], 2), round(s.sd(n), 2)] for n in s.names if n[:2] in ('kf', 'kr')},
                        masses={n: round(s[n], 2) for n in ('M0', 'M1', 'M2')})


def main():
    with ProcessPoolExecutor(1) as ex:
        res = dict(ex.map(_job, (1.0, 0.65)))
    a, b = res[1.0]['gains'], res[0.65]['gains']
    res['ratio_0.65_over_1.0'] = {k: round(b[k][0] / a[k][0], 3) for k in a}
    (CACHE / 'derate_check.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
