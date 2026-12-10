"""bench/stats.py: bootstrap intervals (i.i.d., cluster, two-stage) and paired comparisons."""
import numpy as np

from bench import stats as S


def test_iid_median_ci_covers_and_shrinks():
    rng = np.random.default_rng(1)
    hits, widths = 0, []
    for k in range(60):
        x = rng.normal(2.0, 1.0, 40)
        c = S.ci(x, np.median, n_boot=600, seed=k)
        hits += c.lo <= 2.0 <= c.hi
        widths.append(c.hi - c.lo)
        assert c.lo <= c.est <= c.hi and c.n_units == 40 and c.method == 'iid'
    assert hits >= 50                                   # nominal 95 %: 57 of 60 expected
    wide = S.ci(rng.normal(2.0, 1.0, 10), np.median, n_boot=600)
    assert wide.hi - wide.lo > np.median(widths)


def test_deterministic_and_nan_dropped():
    x = [1.0, 2.0, np.nan, 4.0, 5.0, 7.0]
    a, b = S.ci(x, np.mean, seed=3), S.ci(x, np.mean, seed=3)
    assert (a.est, a.lo, a.hi) == (b.est, b.lo, b.hi)
    assert a.n_rows == 5 and np.isclose(a.est, 3.8)


def test_single_unit_has_no_interval():
    c = S.ci([3.0], np.median)
    assert c.est == 3.0 and np.isnan(c.lo) and np.isnan(c.hi)
    c = S.ci([1.0, 2.0, 3.0], np.median, clusters=['a', 'a', 'a'])
    assert c.n_units == 1 and np.isnan(c.lo)
    e = S.ci([], np.median)
    assert np.isnan(e.est) and e.n_rows == 0


def test_cluster_bootstrap_wider_than_rows_when_clusters_correlated():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 1.0, 8)
    x = np.concatenate([c + rng.normal(0, 0.05, 30) for c in centres])     # 8 bags x 30 near-identical anchors
    cl = np.repeat(np.arange(8), 30)
    naive = S.ci(x, np.mean, n_boot=1000)
    clus = S.ci(x, np.mean, clusters=cl, n_boot=1000)
    assert clus.method == 'cluster' and clus.n_units == 8
    assert (clus.hi - clus.lo) > 3 * (naive.hi - naive.lo)


def test_singleton_clusters_match_iid_distribution():
    rng = np.random.default_rng(5)
    x = rng.exponential(1.0, 50)
    a = S.ci_idx(50, lambda i: np.median(x[i]), n_boot=3000, seed=1)
    b = S.ci_idx(50, lambda i: np.median(x[i]), clusters=np.arange(50), n_boot=3000, seed=2)
    assert abs(a.lo - b.lo) < 0.15 and abs(a.hi - b.hi) < 0.15


def test_two_stage_resamples_inside_clusters():
    rng = np.random.default_rng(2)
    n = 40
    clusters = np.repeat(['bag1', 'bag2'], 20)
    blocks = np.repeat(np.arange(8), 5)                 # 4 windows per bag
    for _ in range(20):
        idx = S.resample_indices(n, rng, clusters, blocks)
        # whole windows only: every drawn window contributes all 5 of its rows
        w, cnt = np.unique(blocks[idx], return_counts=True)
        assert np.all(cnt % 5 == 0)
    c = S.ci(np.arange(n, dtype=float), np.mean, clusters=clusters, blocks=blocks, n_boot=500)
    assert c.method == 'two-stage' and c.n_units == 2 and np.isfinite(c.lo)
    # one cluster -> block bootstrap over that recording's windows still gives an interval
    c1 = S.ci(np.arange(20, dtype=float), np.mean, clusters=['bag'] * 20, blocks=np.repeat(np.arange(4), 5),
              n_boot=500)
    assert c1.n_units == 4 and c1.method == 'cluster' and np.isfinite(c1.lo)


def test_ratio_ci():
    tp = np.array([3, 2, 4, 0, 5])
    fp = np.array([1, 0, 1, 2, 0])
    c = S.ratio_ci(tp, tp + fp, n_boot=500)
    assert np.isclose(c.est, 14 / 18) and c.lo <= c.est <= c.hi <= 1.0


def test_paired_counts_and_interval():
    a = np.array([1.0, 2.0, 3.0, 1.0, np.inf, np.nan, 2.0])
    b = np.array([2.0, 2.5, 2.0, 1.0, 3.0, 1.0, 4.0])
    p = S.paired(a, b, n_boot=500)
    assert p['n'] == 7 and p['n_fail_a'] == 2 and p['n_fail_b'] == 0     # NaN (missing) = a failure, never dropped
    assert (p['wins_a'], p['wins_b'], p['ties']) == (3, 3, 1)    # inf and NaN count as losses for a
    assert p['med_diff_lo'] <= p['med_diff'] <= p['med_diff_hi']
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 0.3, 30)
    q = S.paired(x - 0.5, x, n_boot=500)
    assert q['wins_a'] == 30 and np.isclose(q['med_diff'], -0.5) and q['med_diff_hi'] < 0

