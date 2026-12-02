"""Post-hoc fit-artefact check of the BlueROV2 CFD sway anchors (G2 #10: Y_v = Y_uv = -32?).
Refits Y = sum theta_k phi_k(u,v,r) on the CFD force_table (weighted by 1/sd_Y) with the basis in anchors.json and
with reduced bases, plus leave-one-case-out. Input: docs/experiments/CFD-LEAN/anchors.json. Output: JSON to stdout/file."""
import json, sys, itertools, numpy as np
src, out = sys.argv[1], sys.argv[2]
v = json.load(open(src))['vehicles']['bluerov2_heavy']
T = v['force_table']; stored = {k: v['theta_hydro']['Y'][k]['value'] for k in v['theta_hydro']['Y']}
feat = {'v': lambda u, w, r: w, 'v|v|': lambda u, w, r: w*abs(w), 'uv': lambda u, w, r: u*w, 'ur': lambda u, w, r: u*r,
        'r': lambda u, w, r: r, '|v|r': lambda u, w, r: abs(w)*r}
def fit(basis, rows):
    A = np.array([[feat[b](t['u'], t['v'], t['r']) for b in basis] for t in rows]); y = np.array([t['Y'] for t in rows])
    w = 1/np.array([max(t['sd'][1], 1e-3) for t in rows])
    th, *_ = np.linalg.lstsq(A*w[:, None], y*w, rcond=None)
    return dict(zip(basis, th.round(2).tolist())), float(np.linalg.cond(A*w[:, None]))
res = {'stored': {k: round(x, 2) for k, x in stored.items()}, 'n_cases': len(T),
       'n_cases_with_v': sum(abs(t['v']) > 1e-6 for t in T), 'pure_sway_speeds': sorted({round(t['v'], 3) for t in T if abs(t['u']) < 1e-6 and abs(t['r']) < 1e-6 and abs(t['v']) > 1e-6})}
for name, basis in {'v,v|v|,uv,ur': ['v', 'v|v|', 'uv', 'ur'], 'v,uv,ur': ['v', 'uv', 'ur'], 'v|v|,uv,ur': ['v|v|', 'uv', 'ur'],
                    'v,v|v|,ur (no uv)': ['v', 'v|v|', 'ur']}.items():
    th, c = fit(basis, T); res[name] = {'theta': th, 'cond': round(c, 1)}
loo = [fit(['v', 'v|v|', 'uv', 'ur'], [t for j, t in enumerate(T) if j != i])[0] for i in range(len(T)) if abs(T[i]['v']) > 1e-6]
res['loo_with_v_cases'] = {k: [min(d[k] for d in loo), max(d[k] for d in loo)] for k in ['v', 'v|v|', 'uv']}
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))
