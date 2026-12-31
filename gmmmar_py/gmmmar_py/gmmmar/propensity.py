"""Propensity scores P(M = 1 | X) for the complete cases.

Port of ``src/propensity_score_estimator.py``. The NMMIPW competitor is now
pure Python (fit *and* prediction on new data), so R/rpy2 is no longer needed.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ._utils import as_rng, prepare_xm, to_numpy
from .mixture import GaussianMixtureMAR
from .motivating import MotivatingExample


# --------------------------------------------------------------------------
# NMMIPW (Sun & Tchetgen Tchetgen) -- Python version of NMMIPW::PS
# --------------------------------------------------------------------------
def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _dlink(x, s):
    """Derivative of the link (it has a kink at 0; we use the left/right values)."""
    t = _sigmoid(-np.abs(x))
    dt = t * (1.0 - t)
    return np.where(x <= 0, 2.0 * (1.0 - s) * dt, 2.0 * s * dt)


def _link(x, s):
    """NMMIPW::link_func."""
    t = np.exp(-np.abs(x))
    t = t / (1.0 + t)
    return np.where(x <= 0, t * (1.0 - s) / 0.5, 1.0 - t * s / 0.5)


class NMMIPW:
    """Nonmonotone missingness propensity model fitted by constrained ML.

    ``fit(X, M)`` mirrors ``nmm_preprocessing`` + ``PS`` of the R package
    (COBYLA, box [-4, 4], sigma_star chosen from 1e-5..1e-9 by the objective).
    ``predict(Xtest)`` returns P(M = 1 | x) for complete rows, like the
    ``predict_prop`` R helper of the original code.
    """

    def __init__(self, sigma_grid=10.0 ** (-np.arange(5, 10)), solver="slsqp", xtol_rel=1e-4, maxeval=100_000):
        if solver not in ("slsqp", "cobyla"):
            raise ValueError("solver must be 'slsqp' or 'cobyla'")
        self.solver = solver
        self.sigma_grid = sigma_grid
        self.xtol_rel = xtol_rel
        self.maxeval = maxeval

    def _design(self, Xz, m):
        cols = self.pattern_[m] == 1
        return np.hstack([np.ones((len(Xz), 1)), Xz[:, cols]])

    def fit(self, X, M=None):
        X0, Mf = prepare_xm(X, M)
        O = Mf.astype(int)
        N, K = X0.shape
        code = ((1 - O) * (2 ** np.arange(K))).sum(axis=1)
        uniq = np.unique(code)
        R = np.searchsorted(uniq, code) + 1  # 1 = fully observed
        self.pattern_ = 1 - ((uniq[:, None] >> np.arange(K)) & 1)
        n_pat = len(uniq)
        if not np.all(self.pattern_[0] == 1):
            raise ValueError("No fully observed rows: NMMIPW cannot be used.")
        idx1 = np.flatnonzero(R == 1)
        A = [self._design(X0[R == m + 1], m) for m in range(1, n_pat)]
        Bm = [self._design(X0[idx1], m) for m in range(1, n_pat)]
        sizes = [a.shape[1] for a in A]
        offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        self.offs_ = offs
        n_par = int(offs[-1])
        x0 = np.zeros(n_par)
        # FIX: the start value log(1/M) of the original makes the summed
        # pattern probabilities 2(M-1)/(M+1) > 1 for M > 3, an infeasible
        # start from which COBYLA often never recovers (the returned
        # "propensities" were then negative and got clipped to eps).
        # logit(1/(2M)) gives every pattern probability 1/M: feasible.
        x0[offs[:-1]] = np.log(1.0 / (2 * n_pat - 1))

        def tmp_sum(x, s):
            t = np.zeros(len(idx1))
            for j in range(n_pat - 1):
                t += _link(Bm[j] @ x[offs[j]:offs[j + 1]], s)
            return t

        results = []
        for s in self.sigma_grid:
            best = {"x": None, "f": np.inf}

            def obj(x, grad=None, s=s, best=best):
                g = 0.0
                for j in range(n_pat - 1):
                    g += np.log(_link(A[j] @ x[offs[j]:offs[j + 1]], s)).sum()
                t = tmp_sum(x, s)
                g += np.log(np.maximum(1.0 - t, s)).sum()
                f = -g / N
                if f < best["f"] and np.all(t - 1.0 + s <= 1e-8):
                    best["f"], best["x"] = f, np.array(x)
                return float(f)

            if self.solver == "slsqp":
                xs, fs = self._optimize_slsqp(A, Bm, offs, N, s, x0)
            else:
                xs, fs = self._optimize(obj, lambda x, s=s: tmp_sum(x, s) - 1.0 + s, x0, n_par, len(idx1), best)
            results.append((fs, s, xs))
        self.fits_ = [(float(f), float(sg)) for f, sg, _ in results]
        self.objective_, self.sigma_star_, self.para_ = min(results, key=lambda r: r[0])
        self.n_patterns_ = n_pat
        self.prop_ = 1.0 - tmp_sum(self.para_, self.sigma_star_)  # complete training rows
        return self

    @staticmethod
    def _optimize_slsqp(A, Bm, offs, N, s, x0):
        """Same constrained ML problem solved with SLSQP and analytic gradients
        (much faster than COBYLA for many complete rows)."""
        from scipy.optimize import minimize

        J = len(A)

        def parts(x):
            return [x[offs[j]:offs[j + 1]] for j in range(J)]

        def fun(x):
            b = parts(x)
            g = 0.0
            grad = np.zeros_like(x)
            T = np.zeros(len(Bm[0]))
            dB = []
            for j in range(J):
                za = A[j] @ b[j]
                la = np.maximum(_link(za, s), 1e-300)
                g += np.log(la).sum()
                grad[offs[j]:offs[j + 1]] += A[j].T @ (_dlink(za, s) / la)
                zb = Bm[j] @ b[j]
                T += _link(zb, s)
                dB.append(_dlink(zb, s))
            rest = 1.0 - T
            active = rest > s
            g += np.log(np.where(active, rest, s)).sum()
            w = np.where(active, -1.0 / np.where(active, rest, 1.0), 0.0)
            for j in range(J):
                grad[offs[j]:offs[j + 1]] += Bm[j].T @ (w * dB[j])
            return -g / N, -grad / N

        def cons(x):
            b = parts(x)
            return 1.0 - s - sum(_link(Bm[j] @ b[j], s) for j in range(J))

        def cons_jac(x):
            b = parts(x)
            return -np.hstack([_dlink(Bm[j] @ b[j], s)[:, None] * Bm[j] for j in range(J)])

        r = minimize(fun, x0, jac=True, method="SLSQP", bounds=[(-4.0, 4.0)] * len(x0),
                     constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                     options={"maxiter": 1000, "ftol": 1e-10})
        x = r.x if cons(r.x).min() >= -1e-8 else x0
        return x, fun(x)[0]

    def _optimize(self, obj, cons, x0, n_par, n_cons, best):
        try:
            import nlopt
        except ImportError:  # pragma: no cover - fallback without nlopt
            from scipy.optimize import minimize
            r = minimize(lambda x: obj(x), x0, method="COBYLA",
                         constraints=[{"type": "ineq", "fun": lambda x: -cons(x)}],
                         bounds=[(-4, 4)] * n_par, options={"maxiter": self.maxeval, "tol": self.xtol_rel})
            if best["x"] is not None and best["f"] < r.fun:
                return best["x"], best["f"]
            return r.x, r.fun
        opt = nlopt.opt(nlopt.LN_COBYLA, n_par)
        opt.set_min_objective(obj)
        opt.set_lower_bounds(-4.0 * np.ones(n_par))
        opt.set_upper_bounds(4.0 * np.ones(n_par))

        def mcons(result, x, grad):
            result[:] = cons(x)

        opt.add_inequality_mconstraint(mcons, 1e-8 * np.ones(n_cons))
        opt.set_xtol_rel(self.xtol_rel)
        opt.set_maxeval(self.maxeval)
        try:
            xs = opt.optimize(x0)
            fs = opt.last_optimum_value()
        except Exception:  # e.g. roundoff-limited: R still returns a result
            if best["x"] is None:
                raise
            return best["x"], best["f"]
        # FIX: never return an infeasible point when a feasible one was seen
        if best["x"] is not None and (np.max(cons(xs)) > 1e-8 or best["f"] < fs):
            return best["x"], best["f"]
        return xs, fs

    def predict(self, Xtest):
        """P(M = 1 | x) for complete rows ``Xtest``."""
        Xt = to_numpy(Xtest)
        t = np.zeros(len(Xt))
        for j in range(self.n_patterns_ - 1):
            t += _link(self._design(Xt, j + 1) @ self.para_[self.offs_[j]:self.offs_[j + 1]], self.sigma_star_)
        return 1.0 - t


def nmm_ipw_fast(X, O):
    """Same function as in the original code: propensities of the complete
    training rows (``ps$prop`` in R)."""
    return NMMIPW().fit(X, O).prop_


# --------------------------------------------------------------------------
# GMM-based propensity score
# --------------------------------------------------------------------------
class PropensityScoreEstimator:
    """P(M = m | x^(m)) = p(x^(m) | M = m) P(M = m) / p(x^(m)).

    The denominator is the MAR Gaussian mixture fitted to all data; the
    numerator a complete-data mixture fitted to the rows with pattern ``m``.
    """

    def __init__(self, X=None, M=None, model_k=(1, 10), cov_type="uni_diag", random_state=None):
        if X is None:
            raise ValueError("Missing input: X is None.")
        self.X_input = to_numpy(X)  # may still hold the true values of missing entries
        self.X, self.M = prepare_xm(X, M)
        self.d = self.X.shape[1]
        self.model_k = model_k
        self.cov_type = cov_type
        self.rng = as_rng(random_state)
        self.model = GaussianMixtureMAR(k_range=model_k, cov_type=cov_type,
                                        random_state=self.rng.spawn(1)[0]).fit(self.X, self.M)
        self._cond_models = {}
        self._nmm = None

    def _rows_with(self, m):
        return (self.M == np.asarray(m)[None]).all(axis=1)

    def _log_prob_xp_cond_m(self, Xtest, m):
        """log p(x^(m) | M = m) from a complete-data mixture on the rows with pattern m (cached)."""
        m = np.asarray(m).astype(bool)
        key = tuple(m.astype(int))
        if key not in self._cond_models:
            Xp = self.X[self._rows_with(m)][:, m]
            if len(Xp) < 2:
                raise ValueError(f"Fewer than 2 rows with pattern {key}")
            self._cond_models[key] = GaussianMixtureMAR(k_range=self.model_k, cov_type=self.cov_type,
                                                        random_state=self.rng.spawn(1)[0]).fit(Xp)
        return self._cond_models[key].log_prob_x(to_numpy(Xtest)[:, m])

    def _log_prob_xp(self, Xtest, m):
        """log p(x^(m)) under the MAR mixture (marginal of the observed columns)."""
        return self.model.log_prob_x(Xtest, cols=np.flatnonzero(np.asarray(m) == 1))

    def _phat_M(self, m):
        return self._rows_with(m).mean()

    def _estimate(self, Xtest, m):
        lp1 = self._log_prob_xp_cond_m(Xtest, m)
        lp2 = self._log_prob_xp(Xtest, m)
        return np.exp(lp1 - lp2) * self._phat_M(m)

    def estimate_propensity_score_gmm(self, Xtest):
        Xtest = to_numpy(Xtest)
        if Xtest.shape[1] != self.d:
            raise ValueError(f"Xtest must have {self.d} columns, got shape {Xtest.shape}.")
        return self._estimate(Xtest, np.ones(self.d))

    def estimate_propensity_score_nmm(self, Xtest, fast=None):
        """NMMIPW propensity on ``Xtest`` (complete rows). ``fast`` is kept for
        compatibility: the Python version always predicts on ``Xtest``."""
        Xtest = to_numpy(Xtest)
        if Xtest.shape[1] != self.d:
            raise ValueError(f"Xtest must have {self.d} columns, got shape {Xtest.shape}.")
        if self._nmm is None:
            self._nmm = NMMIPW().fit(self.X, self.M)
        return self._nmm.predict(Xtest)


class MotivatingExamplePSE(MotivatingExample, PropensityScoreEstimator):
    """Propensity scores in the motivating example (true score known)."""

    def __init__(self, type="mar", n=5000, d=2, alpha=0.7, model_k=(1, 10), cov_type="uni_diag", seed=None):
        MotivatingExample.__init__(self, type=type, n=n, d=d, alpha=alpha, model_k=model_k, cov_type=cov_type,
                                   seed=seed)
        X = self.get_X()
        M = self.get_M(X)
        PropensityScoreEstimator.__init__(self, X=X, M=M, model_k=model_k, cov_type=cov_type,
                                          random_state=self.rng.spawn(1)[0])

    def get_Xtest_cond_x1(self):
        """One draw of X1, held fixed for all rows; X2 | X1; X3 independent."""
        X = np.empty((self.n, self.d))
        X[:, 0] = self.rng.standard_normal()
        X[:, 1] = self._conditional(X[:, 0])
        if self.d >= 3:
            X[:, 2:] = self.rng.standard_normal((self.n, self.d - 2))
        return X

    @staticmethod
    def true_score_motivating_example_mar(Xtest):
        """P(M = 1 | x) = (Phi(x1) + Phi(x2)) / 3."""
        Xtest = to_numpy(Xtest)
        return (norm.cdf(Xtest[:, 0]) + norm.cdf(Xtest[:, 1])) / 3

    def estimate_propensity_score_gmm_mar(self, Xtest):
        """GMM score normalised by the sum over the three patterns."""
        m = np.ones(self.d)
        m1, m2 = m.copy(), m.copy()
        m1[0] = 0
        m2[1] = 0
        raw = self._estimate(Xtest, m)
        return raw / (raw + self._estimate(Xtest, m1) + self._estimate(Xtest, m2))
