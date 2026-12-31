"""Data-generating processes (port of ``xu_transform.py``, ``data_generator.py``,
``missing_data_generator.py`` and the data part of ``motivating_example.py``).

Every class takes a ``seed``/``random_state``; every ``get_X``/``sample_truth``
also accepts a ``random_state`` so that parallel Monte-Carlo replicates are
reproducible and independent.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from ._utils import as_rng, to_numpy
from .ampute import AmputeMAR


class XUTransform:
    """Maps between a margin X and its uniform U = F(X)."""

    def __init__(self, distr: str = "normal", df=None, mu=None, sigma=None, pi=None):
        distr = distr.casefold()
        self.df = df
        if distr == "uni":
            self.x_to_u = lambda x: x
            self.u_to_x = lambda u: u
        elif distr == "logistic":
            self.x_to_u = lambda x: stats.logistic.cdf(x)
            self.u_to_x = self._u_to_x_logistic
        elif distr == "normal":
            self.x_to_u = lambda x: stats.norm.cdf(x)
            self.u_to_x = lambda u: stats.norm.ppf(u)
        elif distr == "t":
            self.x_to_u = lambda x: stats.t.cdf(x, self.df)
            self.u_to_x = lambda u: stats.t.ppf(u, self.df)
        elif distr == "gaussian_mixture":
            self.x_to_u = self._x_to_u_gaussian_mixture
            self.u_to_x = None
        else:
            raise NotImplementedError(f"Unknown distribution {distr!r}")

    @staticmethod
    def _u_to_x_logistic(u):
        e = np.finfo(float).eps
        u = np.clip(u, e, 1 - e)
        return np.log(u / (1 - u))

    def _x_to_u_gaussian_mixture(self, X):
        """Marginal mixture CDF of every column: sum_k pi_k Phi((x - mu_kd)/sigma_kd)."""
        X = np.atleast_2d(X)
        cdf = stats.norm.cdf((X[:, None, :] - self.mu[None]) / self.sigma[None])  # (N, K, d)
        return np.einsum("k,nkd->nd", self.pi, cdf)


class DataGenerator(XUTransform):
    """Complete-data distributions used in the simulations.

    ``distr``: ``"normal"`` (AR(1)-like covariance, last variable independent),
    ``"gaussian_mixture"`` (needs ``mu``, ``sigma`` (K, d) and ``pi``), or
    ``"logistic"``, ``"t"``, ``"uni"``: Gaussian copula with the AR(1)-like
    correlation and these margins.
    """

    def __init__(self, distr="normal", mu=None, sigma=None, pi=None, alpha=0.7, c=0.01, df=None, seed=None):
        distr = distr.casefold()
        if distr == "t" and df is None:
            raise ValueError("Student t requires df")
        if distr == "gaussian_mixture" and (mu is None or sigma is None or pi is None):
            raise ValueError("Gaussian mixture requires mu, sigma, pi")
        if c > 1:
            raise ValueError("c is too large (> 1)")
        self.mu = None if mu is None else to_numpy(mu)
        self.sigma = None if sigma is None else to_numpy(sigma)
        self.pi = None if pi is None else to_numpy(pi)
        if self.pi is not None and not np.isclose(self.pi.sum(), 1.0):
            # same rule as the original: weights that do not sum to one are softmaxed
            self.pi = np.exp(self.pi - self.pi.max())
            self.pi /= self.pi.sum()
        super().__init__(distr=distr, df=df, mu=self.mu, sigma=self.sigma, pi=self.pi)
        self.distr = distr
        self.alpha = alpha
        self.c = c
        self.rng_X = as_rng(seed)

    def _rng(self, random_state):
        return self.rng_X if random_state is None else as_rng(random_state)

    def _copula_flowgem(self, n, d, rng):
        """FGM copula on the first two coordinates (kept from the original)."""
        U1 = rng.random(n)
        U = rng.random(n)
        a = self.alpha * (2 * U1 - 1)
        b = 1 - a
        with np.errstate(divide="ignore", invalid="ignore"):
            U2 = (-b + np.sqrt(b**2 + 4 * a * U)) / (2 * a)
        # FIX: the original solved the quadratic with U1 instead of a fresh
        # uniform, so U2 was a deterministic function of U1.
        U2 = np.where(np.abs(a) < 1e-10, U / b, U2)
        return np.column_stack([U1, np.clip(U2, 0, 1), rng.random((n, d - 2))])

    def _ar1_like_covariance(self, d):
        idx = np.arange(d)
        cov = self.alpha ** np.abs(idx[:, None] - idx[None, :]).astype(float)
        cov[-1, :] = 0
        cov[:, -1] = 0
        cov[-1, -1] = 1
        return cov

    def _copula_gaussian(self, n, d, rng):
        L = np.linalg.cholesky(self._ar1_like_covariance(d))
        return stats.norm.cdf(rng.standard_normal((n, d)) @ L.T)

    def _multivariate_gaussian(self, n, d, rng):
        L = np.linalg.cholesky(self._ar1_like_covariance(d))
        return rng.standard_normal((n, d)) @ L.T

    def _gaussian_mixture(self, n, rng):
        z = rng.choice(len(self.pi), size=n, p=self.pi)
        return self.mu[z] + self.sigma[z] * rng.standard_normal((n, self.mu.shape[1]))

    def sample_truth(self, n: int, d: int, random_state=None) -> np.ndarray:
        rng = self._rng(random_state)
        if self.distr == "normal":
            return self._multivariate_gaussian(n, d, rng)
        if self.distr == "gaussian_mixture":
            return self._gaussian_mixture(n, rng)
        return self.u_to_x(self._copula_gaussian(n, d, rng))


def random_gaussian_mixture(k=20, d=20, seed=None):
    """Random mixture used in the notebooks: mu ~ U[-1, 1], sigma ~ U(0, 2),
    pi ~ U(0.1, 1.1) normalised."""
    rng = as_rng(seed)
    mu = rng.random((k, d)) * 2 - 1
    sigma = rng.random((k, d)) * 2
    pi = rng.random(k) + 0.1
    return mu, sigma, pi / pi.sum()


class UtoM:
    """Three-pattern mechanisms on (u1, u2) = (F(X1), F(X2)):
    patterns (all observed), (X2 missing), (X1 missing)."""

    def __init__(self, d: int):
        self.d = d

    @staticmethod
    def _pattern_prop_mar(u1, u2):
        return np.stack([u1 + u2, 2 - u1, 1 - u2], axis=1) / 3

    @staticmethod
    def _pattern_prop_mnar(u1, u2):
        return np.stack([u1 + u2, 2 - u2, 1 - u1], axis=1) / 3

    @staticmethod
    def _pattern_prop_mar_like(u1, u2):
        prod = (u1 - 0.5) * (u2 - 0.5) * 0.5
        return np.stack([np.full_like(u1, 0.5), 0.25 - prod, 0.25 + prod], axis=1)

    def _pattern_prop(self, missing_type, u1, u2, eps, rng):
        if missing_type == "mar":
            return self._pattern_prop_mar(u1, u2)
        if missing_type == "mnar":
            return self._pattern_prop_mnar(u1, u2)
        if missing_type == "mar_like":
            return self._pattern_prop_mar_like(u1, u2)
        if missing_type == "contaminated_mar":
            mar = rng.random(len(u1)) < 1 - eps
            return np.where(mar[:, None], self._pattern_prop_mar(u1, u2), self._pattern_prop_mnar(u1, u2))
        raise ValueError(f"Unknown missing_type {missing_type!r}")

    def masks(self):
        idx = np.arange(self.d)
        return np.stack([np.ones(self.d, int), (idx != 1).astype(int), (idx != 0).astype(int)])

    def get_M(self, missing_type, u1, u2, eps=None, random_state=None):
        rng = as_rng(random_state)
        probs = self._pattern_prop(missing_type, u1, u2, eps, rng)
        u = rng.random((len(probs), 1))
        idx = (probs.cumsum(1) < u).sum(1).clip(max=2)
        return self.masks()[idx]


class MissingDataGenerator(DataGenerator, AmputeMAR, UtoM):
    """Complete data + amputation. Patterns are sampled once at construction."""

    def __init__(self, n: int, d: int, n_pat: int, seed: int = None, distr="normal", mu=None, sigma=None, pi=None,
                 alpha=0.7, c=0.01, df=None):
        ss_x, ss_amp = np.random.SeedSequence(seed).spawn(2)
        DataGenerator.__init__(self, distr=distr, mu=mu, sigma=sigma, pi=pi, alpha=alpha, c=c, df=df, seed=ss_x)
        AmputeMAR.__init__(self, n=n, d=d, n_pat=n_pat, seed=seed)
        UtoM.__init__(self, d=d)
        self.n = n
        self.d = d

    def get_X(self, random_state=None):
        return self.sample_truth(n=self.n, d=self.d, random_state=random_state)

    def get_M_ampute_eps(self, X, eps, c0=0.01, random_state=None):
        Xmis, M, *_ = self.ampute_eps(X, c0=c0, eps=eps, random_state=random_state)
        return Xmis, M

    def get_M_eps_mar(self, X, eps, random_state=None):
        u1 = self.x_to_u(X[:, 0])
        u2 = self.x_to_u(X[:, 1])
        return self.get_M("contaminated_mar", u1=u1, u2=u2, eps=eps, random_state=random_state)
