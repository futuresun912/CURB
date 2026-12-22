"""Statistics used throughout: rank correlations, paired seed-level tests,
partial correlations and Clopper--Pearson bounds.

All inference is at the *seed* level: sets sampled from one trained model are
not independent units, so set-level correlations are descriptive only.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["spearman", "kendall", "topk_overlap", "paired_bootstrap",
           "paired_permutation", "partial_spearman", "clopper_pearson_lower",
           "bootstrap_ci"]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def kendall(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    return float(stats.kendalltau(x[ok], y[ok]).statistic)


def topk_overlap(score, target, k=10, ascending=True):
    """Fraction of the k cheapest sets by ``score`` that are also among the k
    cheapest by ``target``."""
    score, target = np.asarray(score, float), np.asarray(target, float)
    s = np.argsort(score if ascending else -score)[:k]
    t = np.argsort(target if ascending else -target)[:k]
    return len(set(s.tolist()) & set(t.tolist())) / k


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return (float(x.mean()), float(np.quantile(bs, alpha / 2)),
            float(np.quantile(bs, 1 - alpha / 2)))


def paired_bootstrap(a, b, n_boot=10000, alpha=0.05, seed=0):
    """CI for the mean of the per-seed paired difference ``a - b``."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return bootstrap_ci(d, n_boot, alpha, seed)


def paired_permutation(a, b, n_perm=100000, seed=0, alternative="greater"):
    """Sign-flip permutation test on the paired differences."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return float("nan"), float("nan")
    obs = d.mean()
    rng = np.random.default_rng(seed)
    if n <= 20:                       # exact enumeration
        signs = np.array(np.meshgrid(*([[-1, 1]] * n))).T.reshape(-1, n)
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * d).mean(axis=1)
    if alternative == "greater":
        p = float((null >= obs - 1e-15).mean())
    elif alternative == "less":
        p = float((null <= obs + 1e-15).mean())
    else:
        p = float((np.abs(null) >= abs(obs) - 1e-15).mean())
    return float(obs), p


def partial_spearman(x, y, z):
    """Spearman partial correlation of x and y controlling for z."""
    x, y, z = (stats.rankdata(np.asarray(v, float)) for v in (x, y, z))
    def resid(a, b):
        A = np.stack([np.ones_like(b), b], axis=1)
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef
    rx, ry = resid(x, z), resid(y, z)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def clopper_pearson_lower(successes, n, alpha=0.05):
    """One-sided lower confidence bound for a binomial proportion."""
    if successes == 0:
        return 0.0
    if successes == n:
        return float(alpha ** (1.0 / n))
    return float(stats.beta.ppf(alpha, successes, n - successes + 1))
