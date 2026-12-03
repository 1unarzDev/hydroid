"""REPRO2 shared helpers (independent implementation; no study analysis code imported)."""
import glob, json, math, os
import numpy as np

CL = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
EXP = os.path.expanduser("~/hydroid/docs/experiments")
OUT = os.path.join(EXP, "REPRO2")


def load_artifacts(campaign, pattern):
    """All JSON artifacts of a campaign matching a glob pattern -> list of (path, dict)."""
    fs = sorted(glob.glob(os.path.join(CL, campaign, "results", "*", "artifacts", pattern)))
    return [(f, json.load(open(f))) for f in fs]


def upto(ts, rs, B):
    """checkpoints with t <= B (inclusive)."""
    return [(t, r) for t, r in zip(ts, rs) if t <= B + 1e-9]


def final_reg(ts, rs, B):
    return upto(ts, rs, B)[-1][1]


def ttr(ts, rs, eps, B):
    """first logged time (incl. t=0) with regret <= eps and t <= B; 1-s floor; censored at B."""
    for t, r in upto(ts, rs, B):
        if r <= eps:
            return max(t, 1.0), True
    return B, False


def drift(ts, rs, eps, B, sigma=None):
    """returns dict crossed/single/hyst/noise/final_ready for one run."""
    cp = upto(ts, rs, B)
    k1 = next((i for i, (_, r) in enumerate(cp) if r <= eps), None)
    if k1 is None:
        return dict(crossed=False, single=False, hyst=False, noise=False, final_ready=False)
    after = [r for _, r in cp[k1 + 1:]]
    single = any(r > eps for r in after)
    hyst = any(after[i] > 1.5 * eps and after[i + 1] > 1.5 * eps for i in range(len(after) - 1))
    noise = any(r > eps + 2 * sigma for r in after) if sigma is not None else None
    return dict(crossed=True, single=single, hyst=hyst, noise=noise, final_ready=cp[-1][1] <= eps)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def boot_ratio(a, b, n=10000, seed=12345):
    """paired seed bootstrap of mean(a)/mean(b); percentile 95 % CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return float(a.mean() / b.mean()), [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def boot_mean(a, n=10000, seed=12345):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    m = a[idx].mean(1)
    return float(a.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def rankdata(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def agree(claimed, got, rel=0.01, digits=None):
    """match if within 1 % relative, or equal to the printed precision."""
    if claimed == got:
        return True
    if claimed != 0 and abs(got - claimed) / abs(claimed) <= rel:
        return True
    if digits is not None and round(got, digits) == round(claimed, digits):
        return True
    return False


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)
