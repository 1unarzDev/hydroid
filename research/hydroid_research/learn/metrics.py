"""Scoring rules for Gaussian predictives and vehicle-clustered bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, spearmanr

Z90 = 1.6448536269514722


def nll(y, mu, sd):
    return 0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * ((y - mu) / sd) ** 2


def crps(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def cover90(y, mu, sd):
    return (np.abs(y - mu) <= Z90 * sd).astype(float)


def boot_mean(values, clusters, n=2000, seed=0):
    """Mean over rows with a cluster (vehicle) bootstrap 95 % CI: resample clusters with replacement (multinomial
    cluster weights), row mean = sum of cluster sums / sum of cluster counts."""
    values = np.asarray(values, float).ravel()
    cl = np.asarray(clusters).ravel()
    ok = np.isfinite(values)
    values, cl = values[ok], cl[ok]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    u, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(u))
    cnts = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=n).astype(float)
    bs = (W @ sums) / np.maximum(W @ cnts, 1e-12)
    return float(values.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_spearman(x, y, clusters, n=2000, seed=0):
    x, y, cl = np.asarray(x, float), np.asarray(y, float), np.asarray(clusters)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, cl = x[ok], y[ok], cl[ok]
    est = spearmanr(x, y).statistic
    u, inv = np.unique(cl, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    bs = np.empty(n)
    for b in range(n):
        rows = np.concatenate([idx_by[i] for i in rng.integers(len(u), size=len(u))])
        bs[b] = spearmanr(x[rows], y[rows]).statistic
    return float(est), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def auroc(score, label):
    s, l = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(s)
    s, l = s[ok], l[ok]
    if l.sum() == 0 or (~l).sum() == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[l].sum() - l.sum() * (l.sum() + 1) / 2) / (l.sum() * (~l).sum()))


def boot_auroc(score, label, clusters, n=1000, seed=0):
    s, l, cl = np.asarray(score, float), np.asarray(label, bool), np.asarray(clusters)
    est = auroc(s, l)
    u, inv = np.unique(cl, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    bs = []
    for b in range(n):
        rows = np.concatenate([idx_by[i] for i in rng.integers(len(u), size=len(u))])
        bs.append(auroc(s[rows], l[rows]))
    return float(est), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))
