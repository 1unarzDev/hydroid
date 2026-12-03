"""Probabilistic regressors with a common API (multi-output, NaN targets masked):

    m = DeepEnsemble(...).fit(X, Y);  mu, var, epi = m.predict(Xq)      # var total, epi = epistemic part
    m = ARDGP().fit(X, Y);            mu, var, epi = m.predict(Xq)

DeepEnsemble: Lakshminarayanan-style heteroscedastic ensemble (Gaussian NLL, mean + variance heads), members differ by
initialisation; multi-output trunk shared across targets. ARDGP: one exact GP per target, ARD squared-exponential
kernel + white noise, hyperparameters by marginal likelihood (L-BFGS, JAX gradients, float64).
Inputs and targets are standardised on the training set inside each model.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


class _Scaler:
    def fit(self, X):
        self.m = np.nanmean(X, 0)
        s = np.nanstd(X, 0)
        self.s = np.where(s > 1e-9, s, 1.0)
        return self

    def __call__(self, X):
        return (X - self.m) / self.s


# --------------------------------------------------------------------------------------------- deep ensemble
def _init(key, sizes):
    ps = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k1 = jax.random.split(key)
        ps.append((jax.random.normal(k1, (a, b)) * np.sqrt(1.0 / a), jnp.zeros(b)))
    return ps


def _fwd(ps, x):
    h = x
    for W, b in ps[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = ps[-1]
    o = h @ W + b
    T = o.shape[-1] // 2
    return o[..., :T], jax.nn.softplus(o[..., T:]) + 1e-3


def _loss(ps, x, y, mk, wd):
    mu, var = _fwd(ps, x)
    yy = jnp.where(mk, y, 0.0)
    nll = 0.5 * (jnp.log(var) + (yy - mu) ** 2 / var)
    l = jnp.sum(jnp.where(mk, nll, 0.0)) / jnp.maximum(mk.sum(), 1)
    reg = sum(jnp.sum(W ** 2) for W, _ in ps)
    return l + wd * reg


@jax.jit
def _adam_run(ps, x, y, mk, wd, lr, steps_arr):
    g = jax.grad(_loss)
    m0 = jax.tree_util.tree_map(jnp.zeros_like, ps)
    v0 = jax.tree_util.tree_map(jnp.zeros_like, ps)

    def body(c, t):
        ps, m, v = c
        gr = g(ps, x, y, mk, wd)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, gr)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, gr)
        tt = t + 1.0
        ps = jax.tree_util.tree_map(lambda p, a, b: p - lr * (a / (1 - 0.9 ** tt)) / (jnp.sqrt(b / (1 - 0.999 ** tt)) + 1e-8),
                                    ps, m, v)
        return (ps, m, v), None
    (ps, _, _), _ = jax.lax.scan(body, (ps, m0, v0), steps_arr)
    return ps


class DeepEnsemble:
    def __init__(self, members=5, hidden=(64, 64), steps=2000, lr=3e-3, wd=1e-3, seed=0):
        self.members, self.hidden, self.steps, self.lr, self.wd, self.seed = members, hidden, steps, lr, wd, seed

    def fit(self, X, Y):
        self.sx, self.sy = _Scaler().fit(X), _Scaler().fit(Y)
        x = jnp.asarray(self.sx(X))
        yz = self.sy(Y)
        mk = jnp.asarray(np.isfinite(yz))
        y = jnp.asarray(np.nan_to_num(yz))
        sizes = [X.shape[1], *self.hidden, 2 * Y.shape[1]]
        steps = jnp.arange(self.steps, dtype=jnp.float64)
        self.params = []
        for k in range(self.members):
            ps = _init(jax.random.PRNGKey(1000 * self.seed + k), sizes)
            self.params.append(_adam_run(ps, x, y, mk, self.wd, self.lr, steps))
        return self

    def predict(self, Xq):
        x = jnp.asarray(self.sx(Xq))
        mus, vs = zip(*[_fwd(ps, x) for ps in self.params])
        mus, vs = np.stack([np.asarray(a) for a in mus]), np.stack([np.asarray(a) for a in vs])
        mu = mus.mean(0)
        epi = mus.var(0)
        var = vs.mean(0) + epi
        s = self.sy.s
        return mu * s + self.sy.m, var * s ** 2, epi * s ** 2


# --------------------------------------------------------------------------------------------- ARD GP
def _gp_nll(th, X, y):
    D = X.shape[1]
    ell = jnp.exp(th[:D])
    sf2 = jnp.exp(2 * th[D])
    sn2 = jnp.exp(2 * th[D + 1]) + 1e-4
    Z = X / ell
    d2 = jnp.sum(Z ** 2, 1)[:, None] + jnp.sum(Z ** 2, 1)[None, :] - 2 * Z @ Z.T
    K = sf2 * jnp.exp(-0.5 * jnp.maximum(d2, 0)) + sn2 * jnp.eye(X.shape[0])
    Lc = jnp.linalg.cholesky(K)
    a = jax.scipy.linalg.cho_solve((Lc, True), y)
    nll = 0.5 * y @ a + jnp.sum(jnp.log(jnp.diag(Lc)))
    # weak hyperpriors: log lengthscales ~ N(log sqrt(D), 1.5^2); signal/noise log sd ~ N(0, 2^2)
    pen = 0.5 * jnp.sum((th[:D] - jnp.log(jnp.sqrt(D))) ** 2) / 1.5 ** 2 + 0.5 * (th[D] ** 2 + (th[D + 1] + 1) ** 2) / 4
    return nll + pen


_gp_vg = jax.jit(jax.value_and_grad(_gp_nll))


class ARDGP:
    def __init__(self, restarts=2, seed=0):
        self.restarts, self.seed = restarts, seed

    def fit(self, X, Y):
        self.sx, self.sy = _Scaler().fit(X), _Scaler().fit(Y)
        Xs = self.sx(X)
        Yz = self.sy(Y)
        D = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.models = []
        for t in range(Y.shape[1]):
            ok = np.isfinite(Yz[:, t])
            if ok.sum() < 5:
                self.models.append(None)
                continue
            Xt, yt = jnp.asarray(Xs[ok]), jnp.asarray(Yz[ok, t])
            best = None
            for r in range(self.restarts):
                th0 = np.r_[np.log(np.sqrt(D)) + rng.normal(0, 0.5, D), 0.0, -1.0 + rng.normal(0, 0.3)]
                f = lambda th: tuple(np.asarray(z, float) for z in _gp_vg(jnp.asarray(th), Xt, yt))
                def fsafe(th):
                    v, g = f(th)
                    if not (np.isfinite(v) and np.all(np.isfinite(g))):
                        return 1e10, np.zeros_like(th)
                    return v, g
                th0 = np.clip(th0, -6, 6)
                res = minimize(fsafe, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=300),
                               bounds=[(-6.0, 8.0)] * D + [(-5.0, 5.0), (-5.0, 3.0)])
                if np.all(np.isfinite(res.x)) and (best is None or res.fun < best.fun):
                    best = res
            th = best.x if best is not None else th0
            ell, sf2, sn2 = np.exp(th[:D]), np.exp(2 * th[D]), np.exp(2 * th[D + 1]) + 1e-4
            Z = np.asarray(Xt) / ell
            K = sf2 * np.exp(-0.5 * _sqd(Z, Z)) + sn2 * np.eye(len(Z))
            Lc = _chol(K)
            alpha = np.linalg.solve(Lc.T, np.linalg.solve(Lc, np.asarray(yt)))
            self.models.append(dict(Z=Z, ell=ell, sf2=sf2, sn2=sn2, L=Lc, alpha=alpha))
        return self

    def predict(self, Xq):
        Xs = self.sx(Xq)
        n, T = len(Xq), len(self.models)
        mu, var, epi = np.full((n, T), np.nan), np.full((n, T), np.nan), np.full((n, T), np.nan)
        for t, md in enumerate(self.models):
            if md is None:
                continue
            Zq = Xs / md["ell"]
            Ks = md["sf2"] * np.exp(-0.5 * _sqd(Zq, md["Z"]))
            mu[:, t] = Ks @ md["alpha"]
            v = np.linalg.solve(md["L"], Ks.T)
            epi[:, t] = np.maximum(md["sf2"] - np.sum(v * v, 0), 1e-12)
            var[:, t] = epi[:, t] + md["sn2"]
        s = self.sy.s
        return mu * s + self.sy.m, var * s ** 2, epi * s ** 2

    def lengthscales(self):
        return [None if md is None else md["ell"] for md in self.models]


def _chol(K):
    jit = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(K + jit * np.eye(len(K)))
        except np.linalg.LinAlgError:
            jit = 1e-6 if jit == 0 else jit * 10
    raise np.linalg.LinAlgError("cholesky failed after jitter")


def _sqd(A, B):
    return np.maximum(np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2 * A @ B.T, 0.0)
