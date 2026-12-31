"""Gaussian mixture density estimation directly on data with MAR missingness.

NumPy port of ``src/gaussian_mixture.py`` (``SingleMixture`` and
``GaussianMixtureMAR``). The EM algorithm, the four covariance structures, the
BIC/AIC choice of the number of components and the golden-section search over
``k`` are the same as in the torch version. What changed:

* E- and M-step are written as a handful of matrix products instead of
  ``(N, K, D)`` einsum tensors, and all ``n_init`` restarts run as one batch.
* float64 everywhere (the torch code ran in float32).
* bug fixes, see the README (most important: ``impute`` used the variance as
  standard deviation).
"""
from __future__ import annotations

import math

import numpy as np

from ._utils import as_rng, logsumexp, prepare_xm, to_numpy

LOG2PI = math.log(2.0 * math.pi)
COV_TYPES = ("diag", "id", "uni_diag", "uni_id")


def _component_logpdf(X0, M, mu, var):
    """log N(x^(m) | mu_k, diag(var_k)) for every row and component.

    X0: (N, D) with missing entries set to 0, M: (N, D) 0/1 mask,
    mu, var: (P, D). Returns (N, P). Missing coordinates are integrated out,
    which for a diagonal covariance simply means they are dropped.
    """
    inv = 1.0 / var
    A = np.concatenate([LOG2PI + np.log(var) + mu * mu * inv, inv, -2.0 * mu * inv], axis=1)
    B = np.concatenate([M, X0 * X0, X0], axis=1)
    return -0.5 * (B @ A.T)


class SingleMixture:
    """Gaussian mixture with a fixed number of components, fitted by EM on (X, M).

    Same constructor arguments as the torch version; ``device`` is accepted and
    ignored. ``random_state`` makes the fit reproducible.
    """

    def __init__(
        self,
        n_components,
        cov_type,
        max_iter=100,
        tol=1e-6,
        eps=1e-6,
        reg_covar=1e-6,
        n_init=10,
        random_state=None,
        device=None,
    ):
        if cov_type not in COV_TYPES:
            raise ValueError(f"cov_type must be one of {COV_TYPES}, got {cov_type!r}")
        if int(n_components) < 1:
            raise ValueError("n_components must be at least 1")
        self.K = int(n_components)
        self.cov_type = cov_type
        self.max_iter = max_iter
        self.tol = tol
        self.eps = eps
        self.reg_covar = reg_covar
        self.n_init = n_init
        self.rng = as_rng(random_state)

    # ------------------------------------------------------------------ init
    def _initialize(self, X0, M, n_runs):
        """Means drawn (with replacement) from complete rows, equal weights,
        covariance = observed variance of each column. Returns batched params."""
        N, D = X0.shape
        valid = M.all(axis=1)
        col_mean = (X0 * M).sum(0) / np.maximum(M.sum(0), 1.0)
        if valid.any():
            X_valid = X0[valid]
        else:
            # FIX: the torch version tested len(bool_mask) == 0, which is never
            # true, and then crashed. Without complete rows we fall back to rows
            # with missing entries filled by the column means.
            X_valid = np.where(M > 0, X0, col_mean)
        col_var = ((X0 - col_mean) ** 2 * M).sum(0) / np.maximum(M.sum(0) - 1.0, 1.0)
        col_var = np.where(col_var > 0, col_var, 1.0)

        idx = self.rng.integers(0, len(X_valid), size=(n_runs, self.K))
        mu = X_valid[idx] + self.rng.standard_normal((n_runs, self.K, D)) * self.eps
        pi = np.full((n_runs, self.K), 1.0 / self.K)
        cov = np.broadcast_to(col_var, (n_runs, self.K, D)).copy()
        return pi, mu, cov

    # ---------------------------------------------------------------- E-step
    def _e_step_batch(self, X0, M, pi, mu, cov):
        I, K, D = mu.shape
        lp = _component_logpdf(X0, M, mu.reshape(I * K, D), cov.reshape(I * K, D))
        with np.errstate(divide="ignore"):
            weighted = lp.reshape(-1, I, K) + np.log(pi)[None]
        log_norm = logsumexp(weighted, axis=2, keepdims=True)
        resp = np.exp(weighted - log_norm)
        return log_norm[..., 0].sum(0), resp  # (I,), (N, I, K)

    # ---------------------------------------------------------------- M-step
    def _m_step_batch(self, X0, M, resp, mu_old, cov_old):
        N, I, K = resp.shape
        D = X0.shape[1]
        R = resp.reshape(N, I * K)
        Nk = R.sum(0).reshape(I, K)
        stats = R.T @ np.concatenate([M, X0, X0 * X0], axis=1)
        NkM = stats[:, :D].reshape(I, K, D)
        S1 = stats[:, D:2 * D].reshape(I, K, D)
        S2 = stats[:, 2 * D:].reshape(I, K, D)

        pi = Nk / (Nk.sum(1, keepdims=True) + self.eps)
        mu = S1 / (NkM + self.eps)
        # sum_n r_nk m_nd (x_nd - mu_kd)^2, written with sufficient statistics
        ss = np.maximum(S2 - 2.0 * mu * S1 + mu * mu * NkM, 0.0)

        if self.cov_type == "diag":
            cov = ss / (NkM + self.eps)
        elif self.cov_type == "id":
            cov = np.repeat((ss.sum(2) / (NkM.sum(2) + self.eps))[:, :, None], D, axis=2)
        elif self.cov_type == "uni_diag":
            cov = np.repeat((ss.sum(1) / (NkM.sum(1) + self.eps))[:, None, :], K, axis=1)
        else:  # uni_id
            cov = np.broadcast_to((ss.sum((1, 2)) / (NkM.sum((1, 2)) + self.eps))[:, None, None], (I, K, D)).copy()
        cov = cov + self.reg_covar

        # FIX: a coordinate of a component that received (numerically) no
        # observed responsibility used to collapse to mu = 0, var = reg_covar.
        # It now keeps its previous value.
        empty = NkM < 1e-10
        if empty.any():
            mu = np.where(empty, mu_old, mu)
            if self.cov_type == "diag":
                cov = np.where(empty, cov_old, cov)
        return pi, mu, cov

    # ------------------------------------------------------------------- fit
    def _fit_runs(self, X0, M, n_runs):
        N = X0.shape[0]
        pi, mu, cov = self._initialize(X0, M, n_runs)
        active = np.ones(n_runs, dtype=bool)
        prev = np.full(n_runs, -np.inf)
        n_iter = np.zeros(n_runs, dtype=int)
        for it in range(self.max_iter):
            a = np.flatnonzero(active)
            ll, resp = self._e_step_batch(X0, M, pi[a], mu[a], cov[a])
            pi[a], mu[a], cov[a] = self._m_step_batch(X0, M, resp, mu[a], cov[a])
            n_iter[a] = it + 1
            # FIX: tolerance on the change of the *average* log-likelihood
            # (the torch version used the sum over all rows in float32, so it
            # practically never stopped before max_iter).
            done = np.abs(ll - prev[a]) / N < self.tol
            prev[a] = ll
            active[a[done]] = False
            if not active.any():
                break
        # FIX: score the parameters that are returned (the torch version kept
        # the log-likelihood from before the last M-step).
        ll, _ = self._e_step_batch(X0, M, pi, mu, cov)
        return ll, pi, mu, cov, n_iter

    def fit(self, X, M=None):
        X0, M = prepare_xm(X, M)
        N, D = X0.shape
        # run the restarts in batches so that the (N, n_init*K) matrices stay small
        per_batch = max(1, int(2**24 // max(1, N * self.K)))
        best = (-np.inf, None)
        self.all_ll = []
        done = 0
        while done < self.n_init:
            n_runs = min(per_batch, self.n_init - done)
            ll, pi, mu, cov, n_iter = self._fit_runs(X0, M, n_runs)
            self.all_ll.extend(ll.tolist())
            j = int(np.nanargmax(ll))
            if ll[j] > best[0] or best[1] is None:
                best = (ll[j], (pi[j].copy(), mu[j].copy(), cov[j].copy(), int(n_iter[j])))
            done += n_runs
        self.best_ll = float(best[0])
        self.pi, self.mu, self.cov, self.n_iter_ = best[1]
        self.best_params = (self.pi, self.mu, self.cov)
        return self

    # --------------------------------------------------------- after fitting
    def _estimate_log_prob(self, X, M=None):
        """(N, K, D) per-coordinate log densities, 0 for missing coordinates."""
        X0, M = prepare_xm(X, M)
        diff = (X0[:, None, :] - self.mu[None]) * M[:, None, :]
        return -0.5 * (M[:, None, :] * (LOG2PI + np.log(self.cov)[None]) + diff**2 / self.cov[None])

    def _log_prob_nk(self, X, M=None):
        """(N, K) log N(x^(m) | mu_k, Sigma_k) without the weights."""
        X0, M = prepare_xm(X, M)
        return _component_logpdf(X0, M, self.mu, self.cov)

    def _e_step(self, X, M=None):
        X0, M = prepare_xm(X, M)
        with np.errstate(divide="ignore"):
            weighted = _component_logpdf(X0, M, self.mu, self.cov) + np.log(self.pi)
        log_norm = logsumexp(weighted, axis=1, keepdims=True)
        return float(log_norm.sum()), np.exp(weighted - log_norm)

    def sample(self, n_samples, random_state=None):
        rng = as_rng(random_state) if random_state is not None else self.rng
        p = self.pi / self.pi.sum()
        comp = rng.choice(self.K, size=n_samples, p=p)
        X = self.mu[comp] + np.sqrt(self.cov[comp]) * rng.standard_normal((n_samples, self.mu.shape[1]))
        return X, comp


class GaussianMixtureMAR:
    """Gaussian mixture under MAR with the number of components chosen by BIC/AIC.

    Parameters are those of the torch version. ``k_range=(k_min, k_max)`` is
    searched with a golden-section search (``_k_tol`` = width of the final
    window that is brute-forced); an int fixes ``k``. ``random_state`` makes
    the whole fit reproducible. ``device`` is accepted for compatibility and
    ignored.

    All methods accept numpy arrays, pandas DataFrames or torch tensors and
    return numpy arrays. ``M`` (1 = observed, 0 = missing) can be omitted
    everywhere: it is then read from the NaNs of ``X``.
    """

    def __init__(
        self,
        k_range=(1, 20),
        criterion="bic",
        cov_type="uni_diag",
        max_iter=100,
        tol=1e-6,
        eps=1e-6,
        reg_covar=1e-6,
        n_init=20,
        _k_tol=1,
        device=None,
        verbose=False,
        random_state=None,
    ):
        if np.ndim(k_range) == 0:
            k_range = (int(k_range), int(k_range))
        k_min, k_max = int(k_range[0]), int(k_range[1])
        # FIX: k_range=(0, ...) was used throughout the experiments, but a
        # mixture with 0 components crashes; the search now starts at 1.
        self.k_min, self.k_max = max(1, k_min), max(1, k_max)
        if self.k_min > self.k_max:
            raise ValueError(f"k_range must satisfy k_min <= k_max, got {k_range}")
        if criterion not in ("bic", "aic"):
            raise ValueError("criterion must be 'bic' or 'aic'")
        if cov_type not in COV_TYPES:
            raise ValueError(f"cov_type must be one of {COV_TYPES}, got {cov_type!r}")
        self.criterion = criterion
        self.cov_type = cov_type
        self.max_iter = max_iter
        self.tol = tol
        self.eps = eps
        self.reg_covar = reg_covar
        self.n_init = n_init
        self._k_tol = _k_tol
        self.verbose = verbose
        self.random_state = random_state
        self._k_cache = {}

    # ------------------------------------------------------- model selection
    def _num_p(self, D, K):
        if self.cov_type == "diag":  # 2D gaussian parameters per cluster, K-1 weights
            return (2 * D + 1) * K - 1
        if self.cov_type == "id":  # D+1 gaussian parameters per cluster, K-1 weights
            return (D + 2) * K - 1
        if self.cov_type == "uni_diag":  # D locations per cluster, D shared scales, K-1 weights
            return (D + 1) * K + D - 1
        if self.cov_type == "uni_id":  # D locations per cluster, 1 shared scale, K-1 weights
            return (D + 1) * K

    def aic(self, loglik, p):
        return -2 * loglik + 2 * p

    def bic(self, loglik, p, N):
        return -2 * loglik + p * math.log(N)

    def _fit_k(self, X0, M, k):
        """Fit a single k and return (score, model, p), cached."""
        if k in self._k_cache:
            return self._k_cache[k]
        N, D = X0.shape
        p = self._num_p(D, k)
        model = SingleMixture(
            n_components=k,
            cov_type=self.cov_type,
            max_iter=self.max_iter,
            tol=self.tol,
            eps=self.eps,
            reg_covar=self.reg_covar,
            n_init=self.n_init,
            random_state=self._rng.spawn(1)[0],
        ).fit(X0, M)
        loglik = model.best_ll
        score = self.bic(loglik, p, N) if self.criterion == "bic" else self.aic(loglik, p)
        self._k_cache[k] = (score, model, p)
        if self.verbose:
            print(f"  k={k} -> {self.criterion}={score:.4f}")
        return self._k_cache[k]

    def _search_k(self, X0, M):
        """Golden-section search over integer k in [k_min, k_max] minimising
        BIC/AIC (assumes a roughly unimodal score), then brute force on the
        last window."""
        gr = (math.sqrt(5) - 1) / 2
        lo, hi = self.k_min, self.k_max
        if hi - lo > self._k_tol:
            c = int(round(hi - gr * (hi - lo)))
            d = int(round(lo + gr * (hi - lo)))
            fc = self._fit_k(X0, M, c)[0]
            fd = self._fit_k(X0, M, d)[0]
            while hi - lo > self._k_tol:
                # FIX: with integer rounding c and d can coincide; the torch
                # version then moved lo past k_min without ever trying it.
                if c >= d:
                    break
                if fc < fd:
                    hi, d, fd = d, c, fc
                    c = int(round(hi - gr * (hi - lo)))
                    fc = self._fit_k(X0, M, c)[0]
                else:
                    lo, c, fc = c, d, fd
                    d = int(round(lo + gr * (hi - lo)))
                    fd = self._fit_k(X0, M, d)[0]
        for k in range(lo, hi + 1):
            self._fit_k(X0, M, k)
        return min(self._k_cache, key=lambda k: self._k_cache[k][0])

    def fit(self, X, M=None):
        X0, M = prepare_xm(X, M)
        if M.sum() == 0:
            raise ValueError("X has no observed entries")
        self.n_features_in_ = X0.shape[1]
        # FIX: the cache of fitted k's was never cleared, so calling fit a
        # second time on new data silently returned the old models.
        self._k_cache = {}
        self._rng = as_rng(self.random_state)
        self.best_k = self._search_k(X0, M)
        score, self.best_model, _ = self._k_cache[self.best_k]
        self.best_score = score
        self.best_params = self.best_model.best_params
        self.best_ll = self.best_model.best_ll
        self.scores_ = {k: v[0] for k, v in sorted(self._k_cache.items())}
        return self

    # ------------------------------------------------------------ accessors
    @property
    def weights_(self):
        return self.best_model.pi

    @property
    def means_(self):
        return self.best_model.mu

    @property
    def covariances_(self):
        """Diagonal variances, shape (K, D)."""
        return self.best_model.cov

    # ------------------------------------------------------------- sampling
    def sample(self, n_samples, random_state=None):
        """Draw ``n_samples`` complete rows from the fitted mixture.
        Returns ``(X, component)`` like the torch version."""
        return self.best_model.sample(n_samples, random_state=random_state)

    def impute(self, X, M=None, random_state=None, method="draw"):
        """Multiple-imputation draw: pick a component from its posterior given
        the observed part of each row, then draw the missing coordinates from
        that component. ``method='mean'`` returns the conditional mean
        E[x_mis | x_obs] instead of a draw.
        """
        X_in = to_numpy(X)
        X0, M = prepare_xm(X_in, M)
        _, resp = self.best_model._e_step(X0, M)
        mu, var = self.best_model.mu, self.best_model.cov
        if method == "mean":
            fill = resp @ mu
        elif method == "draw":
            rng = as_rng(random_state) if random_state is not None else self.best_model.rng
            u = rng.random((len(resp), 1))
            comp = (resp.cumsum(1) < u).sum(1).clip(max=len(mu) - 1)
            # FIX: the torch version used the variance as standard deviation
            # (mu + sigma * eps with sigma the variance).
            fill = mu[comp] + np.sqrt(var[comp]) * rng.standard_normal(X0.shape)
        else:
            raise ValueError("method must be 'draw' or 'mean'")
        return np.where(M > 0, X0, fill)

    # ------------------------------------------------------------- densities
    def log_prob_N_K_D(self, X, M=None):
        """(N, K, D) per-coordinate component log densities (0 where missing)."""
        return self.best_model._estimate_log_prob(X, M)

    def log_prob_x(self, X, cols=None):
        """log p(x) for every row. With ``cols``, the marginal density of those
        columns: ``X`` may either have ``len(cols)`` columns or all columns
        (the others are then ignored). NaNs are marginalised out."""
        X = np.atleast_2d(to_numpy(X))
        d = self.best_model.mu.shape[1]
        if cols is not None:
            cols = cols[0] if isinstance(cols, tuple) else cols
            cols = np.asarray(to_numpy(cols, dtype=None)).ravel()
            cols = np.flatnonzero(cols) if cols.dtype == bool else cols.astype(int)
            if X.shape[1] == len(cols) and len(cols) != d:
                Xfull = np.full((X.shape[0], d), np.nan)
                Xfull[:, cols] = X
                X = Xfull
            elif X.shape[1] != d:
                raise ValueError(f"X must have {d} or len(cols)={len(cols)} columns")
            keep = np.zeros(d, dtype=bool)
            keep[cols] = True
            # FIX: with full-width X the torch version silently ignored cols.
            X = np.where(keep, X, np.nan)
        elif X.shape[1] != d:
            raise ValueError(f"X must have {d} columns (or pass cols)")
        return self.log_prob_x_m(X)

    def log_prob_x_m(self, X, M=None):
        """log p(x^(m)): density of the observed part of each row, shape (N,)."""
        X0, M = prepare_xm(X, M)
        with np.errstate(divide="ignore"):
            ll = self.best_model._log_prob_nk(X0, M) + np.log(self.best_model.pi)
        return logsumexp(ll, axis=1)

    logpdf = log_prob_x_m

    def density_score(self, X):
        """Mean log density of complete test rows."""
        return float(self.log_prob_x(X).mean())

    def get_resp(self, X, M=None):
        """(N, K) posterior component probabilities given the observed part."""
        return self.best_model._e_step(X, M)[1]

    def which_cluster(self, X, M=None):
        """Most probable component of each row given its observed part.
        CHANGE: uses the posterior (with mixture weights); the torch version
        took the argmax of the component densities without the weights."""
        return np.argmax(self.get_resp(X, M), axis=1)


def fit_gmm_mar(X, M=None, k_range=(1, 20), cov_type="uni_diag", criterion="bic", n_init=20,
                max_iter=100, random_state=None, verbose=False, **kwargs):
    """Fit the MAR Gaussian-mixture density estimator to a data set with NaNs.

    >>> model = fit_gmm_mar(X_na, k_range=(1, 30), random_state=0)
    >>> X_new, _ = model.sample(1000)          # synthetic complete data
    >>> X_imp = model.impute(X_na)             # one stochastic imputation
    >>> model.logpdf(X_test)                   # log density (NaNs marginalised)

    ``X`` may be a numpy array, a pandas DataFrame or a torch tensor.
    """
    model = GaussianMixtureMAR(k_range=k_range, criterion=criterion, cov_type=cov_type, n_init=n_init,
                               max_iter=max_iter, random_state=random_state, verbose=verbose, **kwargs)
    return model.fit(X, M)
