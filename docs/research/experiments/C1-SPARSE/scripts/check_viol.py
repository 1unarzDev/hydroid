import sys, os, json, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.expanduser('~/hydroid'))
from hydroid.theory.planar3 import vehicle, energy_bound
from hydroid.theory.planar3_sparse import build
from hydroid.theory.certify import certify_var
veh = vehicle("cat"); Lx = 6.0
z = np.load(os.path.expanduser('~/hydroid/docs/experiments/MVE-Q3/raw/traj3_cell1.npz'))
Fs = np.concatenate([z['rand_F'], z['opt_F']])[:, 0]          # surge blocks
D = build(veh, Lx, 0.625 * Lx, 30.0)
print('V', D['V'], 'theta', D['thetas'][0])
r = certify_var(D['P'], D['psis'][0], D['mu'], D['mi'], D['thetas'][0], D['T'], 2, solver="SCS", eps=1e-7, max_iters=20000)
w = np.array([float(x) for x in np.atleast_1d(r.get('w', []))]) if 'w' in r else None
print({k: r[k] for k in ('relsd_lb_cert', 'relsd_lb_numeric', 'beta', 'residual_slack')})
rel = np.sqrt(np.diagonal(np.linalg.inv(Fs), axis1=1, axis2=2))[:, 2] / abs(D['thetas'][0][2])
print('stored relsd Xuu min', rel.min())
# evaluate F/T moments of stored trajectories against the relaxation directly
np.save(os.path.expanduser('~/hydroid/docs/experiments/C1-SPARSE/raw/check_Fs.npy'), Fs)
json.dump(dict(r={k: (float(v) if hasattr(v, 'numerator') else v) for k, v in r.items()}), open(os.path.expanduser('~/hydroid/docs/experiments/C1-SPARSE/raw/check_viol.json'), 'w'), default=str)
w = np.array(r['w']); vals = np.einsum('i,nij,j->n', w, Fs, w) / 30.0
print('beta', r['beta'], 'max wFw/T stored', vals.max(), 'n', len(vals))
