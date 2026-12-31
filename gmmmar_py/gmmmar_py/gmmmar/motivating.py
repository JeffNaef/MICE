"""Motivating example of the paper (port of ``src/motivating_example.py``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ._utils import as_rng
from .data import UtoM, XUTransform
from .metrics import energy_distance, energy_distance_faster
from .mixture import GaussianMixtureMAR

RESULT_COLUMNS = ["qx1_gen", "qx1_imp", "corr_gen", "corr_imp", "ed_gen", "ed_imp", "scaled_ed_gen", "scaled_ed_imp"]


class MotivatingExample(XUTransform):
    """X ~ N(0, Sigma) with corr(X1, X2) = alpha (``type='mar'``/``type='mnar'``)
    or independent (``'mar_like'``); three patterns: complete, X2 missing,
    X1 missing, with probabilities driven by (Phi(X1), Phi(X2)).

    ``seed`` makes ``evaluate`` reproducible: replicate b uses its own child seed.
    """

    def __init__(self, type="mar", n=5000, d=2, alpha=0.7, model_k=(1, 10), p=0.1, B=100, n_jobs=-1,
                 cov_type="uni_diag", seed=None):
        if type not in ("mar", "mar_like", "mnar"):
            raise ValueError("type must be 'mar', 'mar_like' or 'mnar'")
        super().__init__("normal")
        self.type = type
        self.n = n
        self.d = d
        self.alpha = alpha
        self.model_k = model_k
        self.p = p
        self.B = B
        self.n_jobs = n_jobs
        self.cov_type = cov_type
        self.seed = seed
        self.rng = as_rng(seed)
        self._utom = UtoM(d)
        self.evaluate = self.evaluate_mar if type in ("mar", "mar_like") else self.evaluate_eps_mnar

    def _cov(self):
        cov = np.eye(self.d)
        if self.type != "mar_like":
            cov[0, 1] = cov[1, 0] = self.alpha
        return cov

    def get_X(self, random_state=None):
        rng = self.rng if random_state is None else as_rng(random_state)
        return rng.standard_normal((self.n, self.d)) @ np.linalg.cholesky(self._cov()).T

    def get_M(self, X, eps=None, random_state=None):
        rng = self.rng if random_state is None else as_rng(random_state)
        u1, u2 = self.x_to_u(X[:, 0]), self.x_to_u(X[:, 1])
        mtype = {"mar": "mar", "mar_like": "mar_like", "mnar": "contaminated_mar"}[self.type]
        return self._utom.get_M(mtype, u1, u2, eps=0.0 if eps is None else eps, random_state=rng)

    def _get_Xtildes(self, X, M, rng):
        model = GaussianMixtureMAR(self.model_k, cov_type=self.cov_type, random_state=rng.spawn(1)[0]).fit(X, M)
        return model.sample(self.n, random_state=rng)[0], model.impute(X, M, random_state=rng)

    def _conditional(self, x, random_state=None):
        """Draw X2 | X1 = x (or X1 | X2) under the bivariate normal."""
        rng = self.rng if random_state is None else as_rng(random_state)
        return self.alpha * x + np.sqrt(1.0 - self.alpha**2) * rng.standard_normal(np.shape(x))

    def _get_conditional_Xtest(self, X, M, random_state=None):
        """Replace the missing coordinate by a draw from p0(x_mis | x_obs)."""
        rng = self.rng if random_state is None else as_rng(random_state)
        Xt = X.copy()
        x1_missing = (M[:, 0] == 0)
        x2_missing = (M[:, 1] == 0)
        Xt[x1_missing, 0] = self._conditional(X[x1_missing, 1], rng)
        Xt[x2_missing, 1] = self._conditional(X[x2_missing, 0], rng)
        return Xt

    def _evaluate(self, eps=None, random_state=None):
        rng = as_rng(random_state)
        X = self.get_X(rng)
        Xtest = self.get_X(rng)
        M = self.get_M(X, eps=eps, random_state=rng)
        gen, imp = self._get_Xtildes(X, M, rng)
        return (
            np.quantile(gen[:, 0], self.p), np.quantile(imp[:, 0], self.p),
            np.corrcoef(gen[:, :2].T)[0, 1], np.corrcoef(imp[:, :2].T)[0, 1],
            energy_distance(Xtest, gen), energy_distance(Xtest, imp),
            energy_distance_faster(Xtest, gen, scale=True), energy_distance_faster(Xtest, imp, scale=True),
        )

    def _seeds(self, k):
        return np.random.SeedSequence(self.seed).spawn(k)

    def evaluate_mar(self):
        seeds = self._seeds(self.B)
        res = Parallel(self.n_jobs)(delayed(self._evaluate)(random_state=s) for s in seeds)
        return pd.DataFrame(np.array(res), columns=RESULT_COLUMNS)

    def evaluate_eps_mnar(self, eps_range=np.arange(0.0, 1.0, 0.1)):
        seeds = self._seeds(self.B * len(eps_range))
        res = Parallel(self.n_jobs)(
            delayed(self._evaluate)(eps=e, random_state=seeds[b * len(eps_range) + j])
            for b in range(self.B) for j, e in enumerate(eps_range)
        )
        return np.array(res).reshape(self.B, len(eps_range), 8).transpose(1, 0, 2)
