import time, sys, resource, json, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.expanduser('~/hydroid'))
from hydroid.theory.planar3 import vehicle
from hydroid.theory.planar3_sparse import build
from hydroid.theory.certify import certify_var
veh = vehicle(sys.argv[1]); Lx = float(sys.argv[2]); cross = sys.argv[3] == "1" if len(sys.argv) > 3 else True
for (blk, i) in [(0, 2), (1, 2), (0, 1)]:
    t = time.time()
    D = build(veh, Lx, 0.625 * Lx, 30.0, cross=cross)
    r = certify_var(D['P'], D['psis'][blk], D['mu'], D['mi'], D['thetas'][blk], D['T'], i, solver="SCS", eps=1e-7, max_iters=20000)
    r = {k: (v if not hasattr(v, 'numerator') else float(v)) for k, v in r.items()}
    print(json.dumps(dict(veh=sys.argv[1], Lx=Lx, cross=cross, param=D['pnames'][blk][i], secs=time.time() - t,
                          rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3, **{k: r[k] for k in ('relsd_lb_cert', 'relsd_lb_numeric', 'numeric_status', 'lin_status', 'residual_slack', 'n_moments')})), flush=True)
