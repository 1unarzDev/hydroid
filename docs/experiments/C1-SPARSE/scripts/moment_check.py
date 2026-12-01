"""Validity unit test: empirical moment vectors of a TRUE simulated trajectory must satisfy every constraint of the
relaxation (Liouville equalities up to quadrature error, PSD blocks up to rounding). Pinpoints invalid constraints."""
import sys, os, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.expanduser('~/hydroid'))
from hydroid.theory.planar3 import vehicle, Sim3
from hydroid.theory.planar3_sparse import build

def traj_states(veh, Lx, Ly, T, V, Tseq, X0, sub=int(os.environ.get("MC_SUB", "24"))):
    sim = Sim3(veh, Lx, Ly, V)
    K = Tseq.shape[0]; n = 2 * sub; h = T / (K * n)
    X = X0[None].copy(); xs = [X[0].copy()]; taus = []
    for k in range(K):
        Tq = Tseq[k][None]
        for _ in range(n):
            k1 = sim.deriv(X, Tq); k2 = sim.deriv(X + .5 * h * k1, Tq); k3 = sim.deriv(X + .5 * h * k2, Tq); k4 = sim.deriv(X + h * k3, Tq)
            X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); xs.append(X[0].copy())
        taus += [Tseq[k] @ veh['B'].T] * n
    xs = np.array(xs); taus = np.array(taus + [taus[-1]])
    return xs, taus, h

def values(S, mon, vals):
    out = np.ones(vals[S.names[0]].shape)
    for i, e in enumerate(mon):
        if e:
            out = out * vals[S.names[i]] ** e
    return out

if __name__ == "__main__":
    veh = vehicle(sys.argv[1]); Lx = float(sys.argv[2]); Ly = .625 * Lx; T = 30.0
    z = np.load(sys.argv[3]); idx = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    D = build(veh, Lx, Ly, T); P = D['P']; S = D['mu'].S; V = D['V']; kf = veh['hi'].max()
    xs, taus, h = traj_states(veh, Lx, Ly, T, V, z['opt_T'][idx], z['opt_X0'][idx])
    N = len(xs); tt = np.linspace(0, 1, N)
    vals = dict(t=tt, x=xs[:, 0] / Lx, y=xs[:, 1] / Ly, c=np.cos(xs[:, 2]), sn=np.sin(xs[:, 2]), u=xs[:, 3] / V[0], v=xs[:, 4] / V[1], r=xs[:, 5] / V[2])
    vals.update(au=np.abs(vals['u']), av=np.abs(vals['v']), ar=np.abs(vals['r']))
    for j, nm in ((0, 'tu'), (1, 'tv'), (2, 'tr')):
        vals[nm] = taus[:, j] / kf
    w = np.ones(N); w[1:-1:2] = 4; w[2:-1:2] = 2; w *= (1.0 / (N - 1)) / 3     # Simpson in scaled time (tau piecewise const: approx)
    ys = []
    for mi, mu in enumerate(P.ms):
        y = np.zeros(len(mu.mon))
        for c, mon in enumerate(mu.mon):
            if mu.name == 'mu':
                # segment-wise Simpson with the segment's constant force (no quadrature across force jumps)
                nseg = z['opt_T'][idx].shape[0]; nper = (N - 1) // nseg; acc = 0.0
                for k in range(nseg):
                    sl = slice(k * nper, (k + 1) * nper + 1)
                    vk = {nm: vv[sl] for nm, vv in vals.items()}
                    tk = z['opt_T'][idx][k] @ veh['B'].T / kf
                    for j, nm in ((0, 'tu'), (1, 'tv'), (2, 'tr')):
                        vk[nm] = np.full(nper + 1, tk[j])
                    ww = np.ones(nper + 1); ww[1:-1:2] = 4; ww[2:-1:2] = 2; ww *= (1.0 / (N - 1)) / 3
                    acc += values(S, mon, vk) @ ww
                y[c] = acc
            else:
                k = 0 if mu.name == 'mu0' else -1
                y[c] = values(S, mon, {nm: np.atleast_1d(vv[k]) for nm, vv in vals.items()})[0]
        ys.append(y)
    P.build(box=True)
    Bv = np.concatenate([np.array([float(b) for b in Bm]) for Bm in P.B]); print("box violations", int((np.abs(np.concatenate(ys)) > Bv * (1 + 1e-9)).sum()))
    yall = np.concatenate(ys)
    res = P.A @ yall - P.b
    print('pos range x', vals['x'].min(), vals['x'].max(), 'y', vals['y'].min(), vals['y'].max(), '|u|max', np.abs(vals['u']).max(), '|v|', np.abs(vals['v']).max(), '|r|', np.abs(vals['r']).max())
    print('max |A y - b|', np.abs(res).max(), 'n eq', len(res))
    worst = np.argsort(-np.abs(res))[:5]
    for e in worst:
        print('  eq', e, res[e])
    for kb, (mi, nb, G) in enumerate(P.blocks):
        Mx = np.zeros((nb, nb))
        for (i, j), d in G.items():
            Mx[i, j] = Mx[j, i] = sum(float(v) * ys[mi][c] for c, v in d.items())
        ev = np.linalg.eigvalsh(Mx).min()
        if ev < -1e-6 * max(1, np.abs(Mx).max()):
            print('  PSD block', kb, 'measure', mi, 'size', nb, 'min eig', ev)
    print('done')
    # identify generators of the worst rows (rows 0..2 are masses)
    from hydroid.theory.moments import test_monomials
    velstate = ["t", "u", "v", "r"]
    gens = test_monomials(S, velstate, 5)
    for e in worst:
        gi = e - 3
        if 0 <= gi < len(gens):
            print('  eq', e, 'gen', {S.names[i]: k for mon in gens[gi].t for i, k in enumerate(mon) if k})
    # information from the empirical moments vs the stored F
    mu = D['mu']; psi = D['psis'][0]
    Fm = np.array([[sum(float(v) * ys[D['mi']][c] for c, v in mu.row_exact(psi[a] * psi[b]).items()) for b in range(4)] for a in range(4)]) * T
    print('F from moments\n', Fm.round(4)); print('stored F\n', z['opt_F'][idx][0].round(4))
