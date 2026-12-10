"""Bootstrap intervals and paired comparisons for the paper's final runs (bench/final.py).

Resampling units (never single anchors: overlapping free-run windows from one recording are strongly correlated):
  world   seeds or generated configurations (one value per unit, or several rows clustered by unit)
  real    whole recordings: bags / sessions as clusters, optionally their driven windows / trials as blocks inside a
          cluster (two-stage cluster bootstrap: draw clusters with replacement, then blocks with replacement inside
          each drawn cluster; Davison & Hinkley 1997 §3.8). With one cluster this reduces to a block bootstrap over
          the blocks of that recording; with one block per cluster to the plain cluster bootstrap.
Intervals are percentile intervals (Efron & Tibshirani 1993 ch. 13) at ``level`` (default 0.95).

    ci(values, np.median)                              # i.i.d. units (seeds/configs)
    ci_idx(n, lambda idx: ..., clusters=bag, blocks=window)   # any statistic of a row subset, clustered rows
    paired(a, b)                                       # wins of a over b (lower is better) + median-difference CI
    paired_lr(a, b)                                    # the plan's paired log-ratio log(a / b): median + mean, CIs
    clopper_pearson(k, n)                              # exact binomial interval for counts (false ready, etc.)

Failures are scored, never dropped (BENCHMARKS §Final evaluation; DATA_LOOP rule 6): a missing / crashed / diverged /
failed unit enters as +inf (the worst score) on its arm. In ``paired`` and ``paired_lr`` a NaN is a missing unit and is
therefore also +inf; both arms failed = a tie. Statistics that meet inf are rank-based (medians with a robust middle,
percentile intervals with 'nearest' quantiles); a mean is reported as the strict mean (inf as soon as one arm failed
somewhere: shown, not hidden) and as the capped mean (each failure set to the worst finite value of that cell).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

N_BOOT = 4000
LEVEL = 0.95


@dataclass
class CI:
    est: float
    lo: float
    hi: float
    n_units: int          # resampled units (clusters if clustered, else rows)
    n_rows: int
    method: str

    def as_dict(self, prefix=''):
        return {f'{prefix}{k}': v for k, v in asdict(self).items()}

    def fmt(self, d=2):
        f = lambda x: '--' if not np.isfinite(x) else f'{x:.{d}f}'        # noqa: E731
        return f'{f(self.est)} [{f(self.lo)}, {f(self.hi)}]'


def _q(x, p):
    return float(np.quantile(x, p, method='nearest' if np.isinf(x).any() else 'linear'))


def rmedian(x, axis=None):
    """Median that is defined with +-inf values: the mean of the two middle values, where a middle pair (finite, inf)
    gives the inf, equal infs give that inf, and (-inf, +inf) gives 0 (half the units failed on each side: a tie)."""
    x = np.asarray(x, float)
    x = x.ravel() if axis is None else np.moveaxis(x, axis, -1)
    x = np.sort(x, axis=-1)
    n = x.shape[-1]
    if n == 0:
        return np.full(x.shape[:-1], np.nan) if x.ndim > 1 else float('nan')
    lo, hi = x[..., (n - 1) // 2], x[..., n // 2]
    with np.errstate(invalid='ignore'):
        m = np.where(lo == hi, lo, np.where(np.isinf(lo) & np.isinf(hi), 0.0,
                                            np.where(np.isinf(lo), lo, np.where(np.isinf(hi), hi, 0.5 * (lo + hi)))))
    return float(m) if np.ndim(m) == 0 else m


def as_failure(x):
    """NaN (missing / not run / crashed without a value) -> +inf: a failure is the arm's worst score."""
    x = np.asarray(x, float)
    return np.where(np.isnan(x), np.inf, x)


def log_ratio(a, b, floor=1e-9):
    """Per-unit log(a / b) with failures: a inf & b finite -> +inf (a loses), b inf & a finite -> -inf, both inf -> 0
    (tie). Errors at or below ``floor`` are floored (an exact zero error cannot make a ratio undefined)."""
    a, b = as_failure(a), as_failure(b)
    aa, bb = np.maximum(a, floor), np.maximum(b, floor)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.log(aa) - np.log(bb)
    return np.where(np.isinf(a) & np.isinf(b), 0.0, r)


def capped(d):
    """Each +-inf replaced by +- the largest finite |value| of the array (the cell's worst finite loss / win); all
    non-finite -> NaN (no finite value to cap at)."""
    d = np.asarray(d, float)
    fin = np.isfinite(d)
    if not fin.any():
        return np.full(d.shape, np.nan)
    m = float(np.max(np.abs(d[fin])))
    return np.where(np.isposinf(d), m, np.where(np.isneginf(d), -m, d))


def clopper_pearson(k, n, level=None):
    """Exact (Clopper-Pearson) interval for k events in n trials: (lo, hi) of the proportion; n = 0 -> (nan, nan)."""
    from scipy.stats import beta
    level = LEVEL if level is None else level
    if n <= 0:
        return float('nan'), float('nan')
    a = (1.0 - level) / 2.0
    lo = 0.0 if k <= 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def _groups(keys):
    """Indices per distinct key, in first-seen order."""
    keys = np.asarray(keys, dtype=object)
    order, idx = {}, []
    for i, k in enumerate(keys):
        if k not in order:
            order[k] = len(idx)
            idx.append([])
        idx[order[k]].append(i)
    return [np.asarray(v, int) for v in idx]


class _Plan:
    """Cluster / block structure of the rows, computed once per interval."""

    def __init__(self, n, clusters=None, blocks=None):
        self.n = n
        if clusters is None and blocks is not None:            # blocks only: plain cluster bootstrap over blocks
            clusters, blocks = blocks, None
        self.cl = None if clusters is None else _groups(clusters)
        self.sub = None
        if self.cl is not None and blocks is not None:
            b = np.asarray(blocks, dtype=object)
            self.sub = [[rows[g] for g in _groups(b[rows])] for rows in self.cl]

    def draw(self, rng):
        if self.cl is None:
            return rng.integers(0, self.n, self.n)
        pick = rng.integers(0, len(self.cl), len(self.cl))
        if self.sub is None:
            return np.concatenate([self.cl[i] for i in pick])
        out = []
        for i in pick:
            sub = self.sub[i]
            out.extend(sub[j] for j in rng.integers(0, len(sub), len(sub)))
        return np.concatenate(out)


def resample_indices(n, rng, clusters=None, blocks=None):
    """One bootstrap draw of row indices (see module doc)."""
    return _Plan(n, clusters, blocks).draw(rng)


def _method(clusters, blocks):
    if clusters is None and blocks is None:
        return 'iid'
    if clusters is None or blocks is None:
        return 'cluster'
    return 'two-stage'


def ci_idx(n, stat, clusters=None, blocks=None, n_boot=N_BOOT, level=LEVEL, seed=0):
    """Percentile CI of ``stat(idx)`` (a statistic of the rows ``idx`` of some data of length n)."""
    est = float(stat(np.arange(n))) if n else float('nan')
    if clusters is not None and blocks is not None and len(_groups(clusters)) < 2:
        clusters = None          # one cluster (e.g. one bag): resample its blocks; within-cluster interval only
    n_units = n if clusters is None and blocks is None else len(_groups(clusters if clusters is not None else blocks))
    if n == 0:
        return CI(float('nan'), float('nan'), float('nan'), 0, 0, _method(clusters, blocks))
    if n_units < 2:
        return CI(est, float('nan'), float('nan'), n_units, n, _method(clusters, blocks))
    rng = np.random.default_rng(seed)
    plan = _Plan(n, clusters, blocks)
    bs = np.empty(n_boot)
    with np.errstate(all='ignore'):
        for k in range(n_boot):
            bs[k] = stat(plan.draw(rng))
    bs = bs[~np.isnan(bs)]
    if bs.size < 0.5 * n_boot:
        return CI(est, float('nan'), float('nan'), n_units, n, _method(clusters, blocks))
    a = (1.0 - level) / 2.0
    return CI(est, _q(bs, a), _q(bs, 1.0 - a), n_units, n, _method(clusters, blocks))


def ci(values, stat=np.median, clusters=None, blocks=None, n_boot=N_BOOT, level=LEVEL, seed=0, dropna=True):
    """Percentile CI of ``stat(values)``; non-finite values are dropped first (with their cluster labels)."""
    v = np.asarray(values, float)
    keep = np.isfinite(v) if dropna else np.ones(v.size, bool)
    v = v[keep]
    c = None if clusters is None else np.asarray(clusters, dtype=object)[keep]
    b = None if blocks is None else np.asarray(blocks, dtype=object)[keep]
    if c is None and b is None and stat in (np.median, np.mean) and v.size >= 2:     # vectorised i.i.d. path
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, v.size, (n_boot, v.size))
        f = rmedian if stat is np.median else stat
        with np.errstate(invalid='ignore'):
            bs = f(v[idx], axis=1)
            est = float(f(v))
        bs = bs[~np.isnan(bs)]
        if bs.size < 0.5 * n_boot:
            return CI(est, float('nan'), float('nan'), v.size, v.size, 'iid')
        a = (1.0 - level) / 2.0
        return CI(est, _q(bs, a), _q(bs, 1.0 - a), v.size, v.size, 'iid')
    f = rmedian if stat is np.median else stat
    return ci_idx(v.size, lambda i: f(v[i]), c, b, n_boot, level, seed)


def ratio_ci(num, den, clusters=None, blocks=None, n_boot=N_BOOT, level=LEVEL, seed=0):
    """CI of sum(num) / sum(den) (precision, recall, coverage, rates) with rows resampled as given."""
    num, den = np.asarray(num, float), np.asarray(den, float)

    def st(i):
        d = den[i].sum()
        return num[i].sum() / d if d > 0 else np.nan
    return ci_idx(num.size, st, clusters, blocks, n_boot, level, seed)


def paired(a, b, clusters=None, blocks=None, n_boot=N_BOOT, level=LEVEL, seed=0, tie_tol=0.0, exclude=None):
    """Paired comparison of per-unit errors ``a`` vs ``b`` (lower is better). Failures are scored, never dropped: a
    non-finite value (NaN = missing / crashed, inf = diverged / failed) is +inf on that arm, both arms failed is a tie.
    Only units in ``exclude`` (a protocol error such as a session-fingerprint mismatch, never a method failure) are
    left out; they are counted in ``n_excluded``. Returns wins of a, wins of b, ties, failures per arm, the median of
    the differences a - b with a percentile CI (rank-robust with inf), and the mean difference with each failure capped
    at the cell's worst finite difference (``mean_diff``; the strict mean is ``mean_diff_strict``)."""
    a, b = as_failure(a), as_failure(b)
    keep = np.ones(a.size, bool) if exclude is None else ~np.asarray(exclude, bool)
    c = None if clusters is None else np.asarray(clusters, dtype=object)[keep]
    k = None if blocks is None else np.asarray(blocks, dtype=object)[keep]
    a, b = a[keep], b[keep]
    with np.errstate(invalid='ignore'):
        d = a - b
    d = np.where(np.isinf(a) & np.isinf(b), 0.0, d)
    wins_a = int(np.sum(d < -tie_tol))
    wins_b = int(np.sum(d > tie_tol))
    ties = int(d.size - wins_a - wins_b)
    med = ci(d, np.median, c, k, n_boot, level, seed, dropna=False) if d.size else ci([], np.median)
    dc = capped(d)
    mean = ci(dc, np.mean, c, k, n_boot, level, seed, dropna=False) if d.size and np.isfinite(dc).all() \
        else CI(float('nan'), float('nan'), float('nan'), 0, int(d.size), 'iid')
    with np.errstate(invalid='ignore'):
        strict = float(np.mean(d)) if d.size else float('nan')
    return dict(n=int(d.size), n_missing=int(np.sum(np.isinf(a) | np.isinf(b))),
                n_fail_a=int(np.isinf(a).sum()), n_fail_b=int(np.isinf(b).sum()), n_excluded=int((~keep).sum()),
                wins_a=wins_a, wins_b=wins_b, ties=ties,
                med_diff=med.est, med_diff_lo=med.lo, med_diff_hi=med.hi, mean_diff=mean.est, mean_diff_lo=mean.lo,
                mean_diff_hi=mean.hi, mean_diff_strict=strict, n_units=med.n_units, method=med.method)


LR_RULE = ('paired log-ratio log(a/b) per unit (lower = a better); a failed / missing / diverged unit = +inf on its arm '
           '(both failed = tie, 0); median log-ratio with percentile bootstrap CI (rank-robust with inf); mean '
           'log-ratio with failures capped at the cell\'s worst finite log-ratio (strict mean in mean_lr_strict); '
           'wins / losses / ties by sign')


def paired_lr(a, b, clusters=None, blocks=None, n_boot=N_BOOT, level=LEVEL, seed=0, exclude=None, floor=1e-9):
    """The plan's paired comparison: per-unit log(a / b) of errors (log_ratio: failures = +inf on their arm), wins
    (lr < 0) / losses (lr > 0) / ties, failures per arm, median and mean log-ratio with percentile bootstrap CIs
    (``clusters``/``blocks`` as in ``ci``), and exp(median) as the practical ratio. See ``LR_RULE``."""
    a, b = as_failure(a), as_failure(b)
    keep = np.ones(a.size, bool) if exclude is None else ~np.asarray(exclude, bool)
    c = None if clusters is None else np.asarray(clusters, dtype=object)[keep]
    k = None if blocks is None else np.asarray(blocks, dtype=object)[keep]
    a, b = a[keep], b[keep]
    lr = log_ratio(a, b, floor)
    n = int(lr.size)
    med = ci(lr, np.median, c, k, n_boot, level, seed, dropna=False) if n else ci([], np.median)
    lc = capped(lr)
    mean = ci(lc, np.mean, c, k, n_boot, level, seed, dropna=False) if n and np.isfinite(lc).all() \
        else CI(float('nan'), float('nan'), float('nan'), 0, n, 'iid')
    with np.errstate(invalid='ignore'):
        strict = float(np.mean(lr)) if n else float('nan')
    ex = (lambda x: float(np.exp(x)) if np.isfinite(x) else (float('inf') if x > 0 else 0.0 if x < 0 else float('nan')))
    return dict(n=n, n_fail_a=int(np.isinf(a).sum()), n_fail_b=int(np.isinf(b).sum()),
                n_excluded=int((~keep).sum()), wins=int(np.sum(lr < 0)), losses=int(np.sum(lr > 0)),
                ties=int(np.sum(lr == 0)), med_lr=med.est, med_lr_lo=med.lo, med_lr_hi=med.hi,
                ratio_med=ex(med.est), mean_lr=mean.est, mean_lr_lo=mean.lo, mean_lr_hi=mean.hi,
                mean_lr_strict=strict, n_units=med.n_units, ci_method=med.method)
