"""Evaluation metrics (port of ``src/metrics.py`` and the helpers in ``src/utils.py``)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist, pdist

from ._utils import as_rng, logsumexp, to_numpy


def energy_distance(X, Y):
    """Squared energy distance 2E|X-Y| - E|X-X'| - E|Y-Y'| (self-pairs excluded)."""
    X, Y = to_numpy(X), to_numpy(Y)
    n, m = len(X), len(Y)
    xy = cdist(X, Y).mean()
    xx = pdist(X).sum() * 2 / (n * (n - 1))
    yy = pdist(Y).sum() * 2 / (m * (m - 1))
    return 2 * xy - xx - yy


def energy_distance_faster(X, Y, scale=True):
    """Energy-distance test statistic used in the experiments (as in FLOWGEM):
    V-statistic times n*m/(n+m) (= n/2 for equal sizes). With ``scale``, both
    samples are standardised with the mean and sd of ``X``.

    FIX: the original normalised both within-sample terms by ``len(X)``,
    which is wrong when the two samples have different sizes.
    """
    X, Y = to_numpy(X), to_numpy(Y)
    if not (np.isfinite(X).all() and np.isfinite(Y).all()) or np.abs(Y).max() > 1e100:
        return np.inf
    if scale:
        center = np.nanmean(X, axis=0)
        scl = np.nanstd(X, axis=0, ddof=1)
        scl = np.where(scl > 0, scl, 1.0)
        X = (X - center) / scl
        Y = (Y - center) / scl
    n, m = len(X), len(Y)
    xx = pdist(X).sum() * 2 / (n * n)
    yy = pdist(Y).sum() * 2 / (m * m)
    xy = cdist(X, Y).mean()
    return (2 * xy - xx - yy) * n * m / (n + m)


def hellinger_normal_gmm(mu0, sigma0, mu, sigma, pi, n_points=10000):
    """Hellinger distance between N(mu0, sigma0^2) and a univariate Gaussian mixture (grid integration)."""
    mu, sigma, pi = map(np.asarray, (mu, sigma, pi))
    lo = min(mu0 - 5 * sigma0, (mu - 5 * sigma).min())
    hi = max(mu0 + 5 * sigma0, (mu + 5 * sigma).max())
    x = np.linspace(lo, hi, n_points)
    p = stats.norm.pdf(x, mu0, sigma0)
    q = (pi[:, None] * stats.norm.pdf(x[None], mu[:, None], sigma[:, None])).sum(0)
    bc = np.sum(np.sqrt(p * q)) * (x[1] - x[0])
    return float(np.sqrt(max(1 - bc, 0.0)))


def hellinger_gaussian_diag_gmm(mu0, cov0, mu, sigma, pi, n_samples=100_000, random_state=None):
    """Monte-Carlo Hellinger distance between N(mu0, cov0) and
    sum_k pi_k N(mu_k, diag(sigma_k^2))."""
    rng = as_rng(random_state)
    mu, sigma, pi = map(np.asarray, (mu, sigma, pi))
    pi = pi / pi.sum()
    p = stats.multivariate_normal(mu0, cov0)
    x = p.rvs(n_samples, random_state=rng).reshape(n_samples, -1)
    log_p = p.logpdf(x)
    log_comp = stats.norm.logpdf(x[:, None, :], mu[None], sigma[None]).sum(2)
    log_q = logsumexp(np.log(pi) + log_comp, axis=1)
    bc = np.exp(0.5 * (log_q - log_p)).mean()
    return float(np.sqrt(max(1 - bc, 0.0)))


def hellinger_distance(p1, p2, eps=1e-8):
    """Hellinger distance between probability vectors (last axis)."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    p1 = p1 / (p1.sum(-1, keepdims=True) + eps)
    p2 = p2 / (p2.sum(-1, keepdims=True) + eps)
    return np.sqrt(((np.sqrt(p1) - np.sqrt(p2)) ** 2).sum(-1)) / np.sqrt(2)


def gmm_cdf(x, mu, sigma, pi):
    return float((np.asarray(pi) * stats.norm.cdf((x - np.asarray(mu)) / np.asarray(sigma))).sum())


def gmm_quantile(p, mu, sigma, pi, tol=1e-10):
    """x with P(X <= x) = p for a univariate Gaussian mixture."""
    from scipy.optimize import brentq
    mu, sigma = np.asarray(mu), np.asarray(sigma)
    lo, hi = (mu - 10 * sigma).min(), (mu + 10 * sigma).max()
    return brentq(lambda x: gmm_cdf(x, mu, sigma, pi) - p, lo, hi, xtol=tol)


def true_quantile(dist, p=0.1, mu=None, sigma=None, pi=None, df=None):
    dist = dist.casefold()
    if dist == "normal":
        return stats.norm.ppf(p)
    if dist == "gaussian_mixture":
        return gmm_quantile(p, mu, sigma, pi)
    if dist == "logistic":
        return stats.logistic.ppf(p)
    if dist in ("t", "student t"):
        return stats.t.ppf(p, df)
    raise ValueError(f"Unknown distribution {dist!r}")


def sample_kde(X, n_samples, bandwidth="scott", shrink=True, random_state=None):
    """Baseline of the density experiment: isotropic Gaussian KDE on the
    standardised complete data, then a draw of ``n_samples`` rows. With
    ``shrink`` the draws are rescaled so each column keeps unit variance."""
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.neighbors import KernelDensity

    rng = as_rng(random_state)
    X = to_numpy(X)
    mu = X.mean(0)
    sd = X.std(0, ddof=1)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    if bandwidth == "cv":
        # FIX: KFold was used but not imported in the notebook
        grid = GridSearchCV(KernelDensity(kernel="gaussian"), {"bandwidth": np.logspace(-1.5, 0.5, 20)},
                            cv=KFold(5, shuffle=True, random_state=int(rng.integers(2**31))))
        kde = grid.fit(Z).best_estimator_
    else:
        kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(Z)
    Z_new = kde.sample(n_samples, random_state=int(rng.integers(2**31)))
    if shrink:
        Z_new = Z_new / np.sqrt(1.0 + kde.bandwidth_**2)
    return Z_new * sd + mu
