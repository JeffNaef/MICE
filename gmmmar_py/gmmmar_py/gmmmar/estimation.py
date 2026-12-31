"""Parametric estimation by generation / imputation / IPW (port of
``src/parametric_estimation.py``)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

from ._utils import to_numpy
from .propensity import PropensityScoreEstimator


class ParametricEstimation(PropensityScoreEstimator):
    """Estimate means, quantiles and regressions from (X, M).

    ``generation`` draws ``n_sim`` rows from the fitted MAR mixture,
    ``imputation`` imputes the missing entries, ``*_ipw`` reweights the
    complete cases by 1 / propensity score (GMM-based or NMMIPW).
    """

    def __init__(self, X, M=None, n_sim=None, k_range=(1, 20), cov_type="uni_diag", random_state=None):
        PropensityScoreEstimator.__init__(self, X=X, M=M, model_k=k_range, cov_type=cov_type,
                                          random_state=random_state)
        self.n_sim = self.X.shape[0] if n_sim is None else n_sim
        self.Xc = self.X[(self.M == 1).all(axis=1)]
        self._ps_cache = {}

    def _propensity_score_Xc(self, method, eps=1e-3, fast=True):
        if method not in ("gmm", "nmm"):
            raise NotImplementedError(method)
        if method not in self._ps_cache:  # each score is computed once per data set
            if method == "gmm":
                self._ps_cache[method] = self.estimate_propensity_score_gmm(self.Xc)
            else:
                self._ps_cache[method] = self.estimate_propensity_score_nmm(self.Xc)
        return np.clip(self._ps_cache[method], eps, None)

    def _draw(self):
        return self.model.sample(self.n_sim, random_state=self.rng)[0]

    def mean_by_generation(self):
        return self._draw().mean(axis=0)

    def mean_by_ipw(self, propensity_score):
        return np.average(self.Xc, axis=0, weights=1 / to_numpy(propensity_score))

    def quantile_by_generation(self, var_index=0, p=0.1):
        return np.quantile(self._draw()[:, var_index], p)

    def quantile_by_ipw(self, var_index=0, p=0.1, propensity_score=None):
        return np.quantile(self.Xc[:, var_index], p, method="inverted_cdf", weights=1 / to_numpy(propensity_score))

    def estimate(self, func):
        return func(self._draw())

    def linear_regression(self, Ycol, method, eps=1e-3, propensity_score=None):
        """Regress column ``Ycol`` on all others. ``method``: generation,
        imputation, complete (true complete data), complete-case, gmm_ipw,
        nmmipw (``nmmipw_R`` is an alias), or ipw with a given score."""
        def split(A):
            mask = np.arange(A.shape[1]) != Ycol % A.shape[1]
            return A[:, mask], A[:, Ycol]

        if method in ("generation", "imputation", "complete", "complete-case"):
            XY = {"generation": self._draw,
                  "imputation": lambda: self.model.impute(self.X, self.M, random_state=self.rng),
                  "complete": lambda: self.X_input,
                  "complete-case": lambda: self.Xc}[method]()
            if method == "complete" and np.isnan(XY).any():
                raise ValueError("'complete' needs the complete data: pass X without NaNs and the mask M")
            return LinearRegression().fit(*split(XY))
        if method in ("gmm_ipw", "nmmipw", "nmmipw_R", "ipw"):
            if method == "ipw":
                if propensity_score is None:
                    raise ValueError("propensity_score must be given if method is 'ipw'")
            else:
                if propensity_score is not None:
                    raise ValueError("propensity_score can only be given if method is 'ipw'")
                propensity_score = self._propensity_score_Xc("gmm" if method == "gmm_ipw" else "nmm", eps=eps)
            Xm0, Ym0 = split(self.Xc)
            return LinearRegression().fit(Xm0, Ym0, sample_weight=1 / to_numpy(propensity_score))
        raise NotImplementedError(f"The method {method} was not implemented for linear regression.")
