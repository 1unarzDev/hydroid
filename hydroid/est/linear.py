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

    def solve(self, iters=3, ess=1.0, rows=None):
        names = list(self.params)
        idx = {n: i for i, n in enumerate(names)}
        mu = np.array([self.params[n].mu for n in names])
        P = 1.0 / np.array([self.params[n].sd for n in names]) ** 2
        Xs, ys = [], []
        for b in self.blocks:
            m = rows if rows is not None else slice(None)
            X = np.zeros((len(b.y[m]), len(names)))
            for k, c in b.cols.items():
                X[:, idx[k]] = c[m]
            Xs.append(X)
            ys.append(b.y[m])
        sig = [b.sigma for b in self.blocks]
        for _ in range(iters):
            H = np.diag(P)
            g = P * mu
            for X, y, s in zip(Xs, ys, sig):
                w = 1.0 / (s * s * ess)
                H = H + w * X.T @ X
                g = g + w * X.T @ y
            mean, cov = self._kkt(H, g, names, idx)
            new = []
            for X, y in zip(Xs, ys):
                r = y - X @ mean
                new.append(max(float(np.sqrt(np.mean(r * r))) if len(r) else 1.0, 1e-9))
            sig = new
        rss = sum(float(np.sum((y - X @ mean) ** 2)) / (s * s) for X, y, s in zip(Xs, ys, sig))
        # profile objective: Gaussian negative log-likelihood up to a constant (noise levels free)
        nll = sum(len(y) * np.log(s) for y, s in zip(ys, sig))
        return Solution(names, mean, cov, {b.name: s for b, s in zip(self.blocks, sig)}, nll,
                        sum(len(y) for y in ys))

    def _kkt(self, H, g, names, idx):
        Hi = np.linalg.inv(H)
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
