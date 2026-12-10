"""A Bayesian linear model built row-block by row-block: y_b = sum_p X_b[p] theta_p + e_b, e_b ~ N(0, s_b^2),
theta ~ N(mu, diag(sd^2)). Each block (one equation of motion) gets its own noise level, re-estimated from its
residuals; ``ess`` divides the row count of a block to account for time-correlated noise (smoothed derivatives)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Param:
    name: str
    mu: float
    sd: float


@dataclass
class Block:
    name: str
    y: np.ndarray
    cols: dict                     # param name -> column (len(y),)
    sigma: float = 1.0


@dataclass
class Solution:
    names: list
    mean: np.ndarray
    cov: np.ndarray
    sigma: dict                    # block -> residual sd
    rss: float                     # weighted residual sum (for profiling)
    n: int

    def __getitem__(self, name):
        return float(self.mean[self.names.index(name)])

    def sd(self, name):
        i = self.names.index(name)
        return float(np.sqrt(self.cov[i, i]))

    def get(self, name, default=0.0):
        return self[name] if name in self.names else default


@dataclass
class Problem:
    params: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)
    constraints: list = field(default_factory=list)   # (coefs {name: c}, value): sum c * theta = value, exactly

    def constrain(self, coefs, value):
        self.constraints.append((dict(coefs), float(value)))

    def param(self, name, mu, sd):
        if name not in self.params:
            self.params[name] = Param(name, float(mu), max(float(sd), 1e-9))
        return name

    def block(self, name, y, cols, sigma=1.0):
        self.blocks.append(Block(name, np.asarray(y, float), {k: np.asarray(v, float) for k, v in cols.items()},
                                 float(sigma)))

    def solve(self, iters=3, ess=1.0, rows=None, bounds=None):
        """MAP and covariance. Each block enters through its Gram matrix [X y]^T [X y] over its own columns only
        (never a dense row x every-parameter matrix), so the noise re-estimation loop costs nothing per row.
        ``bounds``: {name: (lo, hi)} box constraints, solved exactly (bounded least squares on the square root of
        the normal equations), not clipped; ``Solution.active`` names the parameters that end on a bound."""
        names = list(self.params)
        idx = {n: i for i, n in enumerate(names)}
        mu = np.array([self.params[n].mu for n in names])
        P = 1.0 / np.array([self.params[n].sd for n in names]) ** 2
        grams = []
        for b in self.blocks:
            m = rows if rows is not None else slice(None)
            keys = [k for k in b.cols if k in idx]
            y = b.y[m]
            Z = np.empty((len(y), len(keys) + 1))
            for j, k in enumerate(keys):
                Z[:, j] = b.cols[k][m]
            Z[:, -1] = y
            grams.append(([idx[k] for k in keys], Z.T @ Z, len(y)))
            del Z
        sig = [b.sigma for b in self.blocks]
        lo, hi = _box(bounds, names)
        for _ in range(iters):
            H = np.diag(P)
            g = P * mu
            for (ix, G, n), s in zip(grams, sig):
                w = 1.0 / (s * s * ess)
                H[np.ix_(ix, ix)] += w * G[:-1, :-1]
                g[ix] += w * G[:-1, -1]
            mean, cov = self._kkt(H, g, names, idx, lo, hi)
            sig = [max(float(np.sqrt(max(_rss(G, mean[ix]), 0.0) / n)) if n else 1.0, 1e-9)
                   for ix, G, n in grams]
            # an equation the log never excites fits to ~0 residual and would weigh 1e18x: no block may claim more
            # than 1/SIG_REL_FLOOR x the accuracy of the noisiest one (numerical guard; dev fits span < 6x)
            top = max(sig) if sig else 1.0
            sig = [max(x, SIG_REL_FLOOR * top) for x in sig]
        rss = sum(max(_rss(G, mean[ix]), 0.0) / (s * s) for (ix, G, n), s in zip(grams, sig))
        # profile objective: Gaussian negative log-likelihood up to a constant (noise levels free)
        nll = sum(n * np.log(s) for (_, _, n), s in zip(grams, sig))
        sol = Solution(names, mean, cov, {b.name: s for b, s in zip(self.blocks, sig)}, nll,
                       sum(n for _, _, n in grams))
        sol.active = _active(mean, lo, hi, names, np.sqrt(np.diag(cov)))
        return sol

    def _kkt(self, H, g, names, idx, lo=None, hi=None):
        bounded = lo is not None and (np.any(np.isfinite(lo)) or np.any(np.isfinite(hi)))
        Hi = np.linalg.inv(H)
        if bounded:
            if self.constraints:
                raise NotImplementedError('bounds together with equality constraints')
            return _bounded_qp(H, g, lo, hi, Hi @ g), Hi
        if not self.constraints:
            return Hi @ g, Hi
        C = np.zeros((len(self.constraints), len(names)))
        d = np.zeros(len(self.constraints))
        for k, (coefs, val) in enumerate(self.constraints):
            for n, c in coefs.items():
                C[k, idx[n]] = c
            d[k] = val
        x0 = Hi @ g
        S = C @ Hi @ C.T
        K = Hi @ C.T @ np.linalg.inv(S)
        mean = x0 - K @ (C @ x0 - d)
        cov = Hi - K @ C @ Hi
        return mean, 0.5 * (cov + cov.T)


SIG_REL_FLOOR = 1e-3


def _rss(G, th):
    """sum (y - X th)^2 from the Gram matrix of [X y]."""
    return float(G[-1, -1] - 2 * th @ G[:-1, -1] + th @ G[:-1, :-1] @ th)


def _box(bounds, names):
    if not bounds:
        return None, None
    lo = np.array([bounds.get(n, (-np.inf, np.inf))[0] for n in names], float)
    hi = np.array([bounds.get(n, (-np.inf, np.inf))[1] for n in names], float)
    return lo, hi


def _bounded_qp(H, g, lo, hi, x_free):
    """argmin 1/2 x^T H x - g^T x on the box [lo, hi] (H positive definite): bounded least squares on
    || L^T x - L^-1 g || with H = L L^T. The unconstrained optimum is returned untouched when it is feasible."""
    if np.all(x_free >= lo) and np.all(x_free <= hi):
        return x_free
    from scipy.linalg import solve_triangular
    from scipy.optimize import lsq_linear
    try:
        L = np.linalg.cholesky(H)
        b = solve_triangular(L, g, lower=True)
    except np.linalg.LinAlgError:
        # numerically indefinite (an equation the log never excites: its residual sd -> 0 and its weight explodes,
        # e.g. a surge-only log's sway rows): the same problem on H = V diag(e) V^T with e floored at eps x max(e)
        e, V = np.linalg.eigh(0.5 * (H + H.T))
        e = np.maximum(e, np.finfo(float).eps * max(float(e.max()), 1e-300))
        L = V * np.sqrt(e)
        b = (V.T @ g) / np.sqrt(e)
    r = lsq_linear(L.T, b, bounds=(lo, hi), method='bvls', tol=1e-12)
    return r.x


def _active(x, lo, hi, names, sd, tol=1e-6):
    """Names whose value sits on a bound (within tol x its sd): (name, 'lower' | 'upper', bound)."""
    if lo is None:
        return []
    out = []
    for i, n in enumerate(names):
        s = max(float(sd[i]), 1e-12)
        if np.isfinite(lo[i]) and x[i] - lo[i] <= tol * s:
            out.append((n, 'lower', float(lo[i])))
        elif np.isfinite(hi[i]) and hi[i] - x[i] <= tol * s:
            out.append((n, 'upper', float(hi[i])))
    return out
