"""Pure-Python version of ``mice::ampute`` and of the amputation helpers.

Replaces the rpy2 calls into R (``src/r_funcs.py``, ``src/ampute_mar.py`` and
``mixed_ampute`` from the cancer notebook). The algorithm follows mice 3.16
step by step (pattern candidates, standardised weighted sum scores, logistic
probabilities with a shift solved for ``prop``). The random numbers differ
from R, so single draws differ, but the distribution of the missingness is the
same (checked against R in ``tests/test_ampute.py``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._utils import as_rng, to_numpy

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(80)
_GH_W = _GH_W / _GH_W.sum()


def _logit_inv(x):
    return 1.0 / (1.0 + np.exp(-x))


def _type_formula(type_):
    """Missingness probability as a function of the standardised score x."""
    if type_ == "LEFT":
        return lambda x, b: _logit_inv(np.mean(x) - x + b)
    if type_ == "MID":
        return lambda x, b: _logit_inv(-np.abs(x - np.mean(x)) + 0.75 + b)
    if type_ == "TAIL":
        return lambda x, b: _logit_inv(np.abs(x - np.mean(x)) - 0.75 + b)
    if type_ == "RIGHT":
        return lambda x, b: _logit_inv(-np.mean(x) + x + b)
    raise ValueError("type must be LEFT, MID, TAIL or RIGHT")


def _solve_shift(type_, prop):
    """Shift b such that E[prob(Z, b)] = prop for Z ~ N(0, 1).
    mice does this with a binary search on 10,000 simulated normals; we use
    Gauss-Hermite quadrature, which is exact up to ~1e-10."""
    z = _GH_X

    def g(b):
        # mean(x) of a standard normal is 0; evaluate formula with the mean fixed at 0
        if type_ == "RIGHT":
            p = _logit_inv(z + b)
        elif type_ == "LEFT":
            p = _logit_inv(-z + b)
        elif type_ == "MID":
            p = _logit_inv(-np.abs(z) + 0.75 + b)
        else:
            p = _logit_inv(np.abs(z) - 0.75 + b)
        return float(_GH_W @ p) - prop

    lo, hi = -8.0, 8.0  # same search range as mice's bin.search
    if g(lo) > 0:
        return lo
    if g(hi) < 0:
        return hi
    return brentq(g, lo, hi, xtol=1e-10)


def _scale(a):
    """R's scale(): centre and divide by the sd with ddof=1."""
    return (a - a.mean(0)) / a.std(0, ddof=1)


def ampute(data, prop=0.5, patterns=None, freq=None, mech="MAR", weights=None, std=True,
           cont=True, type="RIGHT", bycases=True, random_state=None, return_details=False):
    """Generate missing values like ``mice::ampute``.

    Parameters follow mice: ``patterns`` is a (n_patterns, d) 0/1 matrix with
    0 = made missing, ``freq`` the relative frequency of each pattern,
    ``prop`` the proportion of incomplete rows (``bycases=True``) or of missing
    cells (``bycases=False``), ``mech`` one of MCAR/MAR/MNAR, ``weights`` the
    (n_patterns, d) weights of the sum scores (default: observed variables for
    MAR, missing variables for MNAR), ``type`` one of RIGHT/LEFT/MID/TAIL
    (a string or one per pattern). The odds-based discrete version
    (``cont=False``) is not ported.

    Returns the amputed copy of ``data`` (a DataFrame if ``data`` was one,
    otherwise a float array with NaNs). With ``return_details=True`` also a
    dict with the candidate pattern of each row and the probabilities.
    """
    if not cont:
        raise NotImplementedError("Only the continuous (cont=True) version of ampute is ported")
    rng = as_rng(random_state)
    is_df = isinstance(data, pd.DataFrame)
    X = to_numpy(data)
    if np.isnan(X).any():
        raise ValueError("Data cannot contain NaNs")
    n, d = X.shape
    if d < 2:
        raise ValueError("Data should contain at least two columns")
    if prop > 1:
        prop = prop / 100
    if not 0 <= prop <= 1:
        raise ValueError("prop must be in [0, 1] (or a percentage)")

    if patterns is None:
        patterns = 1 - np.eye(d, dtype=int)
    patterns = np.atleast_2d(to_numpy(patterns, dtype=int))
    if patterns.shape[1] != d:
        raise ValueError("patterns must have one column per variable")
    if not np.isin(patterns, (0, 1)).all():
        raise ValueError("patterns can only contain 0 and 1")
    freq = np.full(len(patterns), 1 / len(patterns)) if freq is None else np.asarray(freq, float)
    freq = freq / freq.sum()

    # patterns with merely ones produce no missingness: drop them, rescale prop
    ones = patterns.all(axis=1)
    if ones.any():
        prop = (1 - freq[ones].sum()) * prop
        patterns, freq = patterns[~ones], freq[~ones] / freq[~ones].sum()
        if weights is not None and len(np.atleast_2d(weights)) == len(ones):
            weights = np.atleast_2d(weights)[~ones]
    if len(patterns) == 0:
        raise ValueError("All patterns contain merely ones: nothing to ampute")
    if mech not in ("MCAR", "MAR", "MNAR"):
        raise ValueError("mech must be MCAR, MAR or MNAR")
    if mech == "MAR" and (~patterns.any(axis=1)).any():
        raise ValueError("A pattern with merely zeros is not possible when mech is MAR")

    if not bycases:  # prop is a proportion of cells: convert to a proportion of rows
        n_miss = (patterns == 0).sum(1)
        cases = prop * n * d * freq / n_miss
        if cases.sum() > n:
            raise ValueError("Proportion of missing cells too large for these patterns")
        prop = cases.sum() / n

    if weights is None:
        weights = patterns.astype(float) if mech != "MNAR" else 1.0 - patterns
    weights = np.atleast_2d(to_numpy(weights))
    if weights.shape != patterns.shape:
        raise ValueError("weights and patterns do not match")

    types = [type] * len(patterns) if isinstance(type, str) else list(type)
    prop_r = round(prop, 3)  # mice rounds prop to 3 decimals here

    P = rng.choice(len(patterns), size=n, p=freq)
    probs = np.zeros(n)
    for i in range(len(patterns)):
        rows = np.flatnonzero(P == i)
        if len(rows) == 0:
            continue
        if mech == "MCAR":
            probs[rows] = prop
            continue
        cand = X[rows]
        if std and len(rows) > 1 and not (cand.std(0) == 0).any():
            cand = _scale(cand)
        scores = cand @ weights[i]
        if len(scores) > 1 and np.unique(scores).size != 1:
            scores = _scale(scores)
            shift = _solve_shift(types[i], prop_r)
            probs[rows] = _type_formula(types[i])(scores, shift)
        else:
            probs[rows] = prop_r

    amputed = rng.random(n) < probs
    out = X.copy()
    for i in range(len(patterns)):
        rows = amputed & (P == i)
        out[np.ix_(rows, patterns[i] == 0)] = np.nan
    if is_df:
        out = pd.DataFrame(out, columns=data.columns, index=data.index)
    if return_details:
        return out, {"cand": P, "prob": probs, "amputed": amputed, "patterns": patterns, "freq": freq, "prop": prop}
    return out


# --------------------------------------------------------------------------
# AmputeMAR: same interface as src/ampute_mar.py, without R
# --------------------------------------------------------------------------
class AmputeMAR:
    """Pattern sampling and (contaminated) MAR amputation.

    Same constructor and methods as the original class. Differences:
    ``ampute``/``ampute_eps`` return numpy arrays and draw new random numbers
    on each call (the original reset R's seed to the same value on every call,
    so all Monte-Carlo replicates got the same candidate patterns).
    """

    def __init__(self, n: int, d: int, n_pat: int, seed: int = None):
        if n_pat is not None and n_pat < 1:
            raise ValueError("Number of patterns should be at least 1")
        self.n = n
        self.d = d
        self.n_pat = n_pat
        self.seeds = np.random.SeedSequence(seed).spawn(3)
        self.rng, self.rng_amp, self.rng_eps = [np.random.default_rng(s) for s in self.seeds]
        self.patterns = self.sample_patterns()

    def sample_patterns(self) -> np.ndarray:
        """Sample incomplete patterns once (1 = observed, 0 = missing).
        Last column is always observed; all-ones rows are excluded."""
        while True:
            if self.n_pat is None:
                self.n_pat = int(self.rng.integers(3, max(round(self.n / 100), 3) + 1))
            patterns = self.rng.integers(0, 2, size=(self.n_pat, self.d - 1))
            patterns = np.hstack([patterns, np.ones((self.n_pat, 1), dtype=int)])
            incomplete = patterns[~patterns.all(axis=1)]
            if incomplete.shape[0] > 0:
                return incomplete

    def ampute(self, X, prop: float = None, miss_mech: str = "MAR", miss_type: str = "RIGHT",
               weights=None, random_state=None):
        """Returns ``(X_NA, M)``. Default ``prop`` = n_pats / (n_pats + 1), i.e.
        complete cases as frequent as each incomplete pattern."""
        X = to_numpy(X)
        n_pats = len(self.patterns)
        if prop is None:
            prop = n_pats / (n_pats + 1)
        rng = self.rng_amp if random_state is None else as_rng(random_state)
        X_NA = ampute(X, prop=prop, patterns=self.patterns, mech=miss_mech, type=miss_type,
                      weights=weights, bycases=True, random_state=rng)
        return X_NA, (~np.isnan(X_NA)).astype(int)

    def ampute_eps(self, X, c0: float = 0.01, eps: float = 0.0, prop: float = 0.5, random_state=None):
        """MAR amputation contaminated by a fraction ``eps`` of MNAR rows.

        A fraction ``c0`` of rows is kept complete, each other row is MNAR with
        probability eps/(1-c0) and MAR otherwise; both groups are amputed with
        ``ampute`` (``prop`` = mice's default 0.5, as in the original).
        Returns ``(X_NA, M, complete, mnar, mar)``.
        """
        rng = self.rng_eps if random_state is None else as_rng(random_state)
        X = to_numpy(X)
        n = len(X)
        complete = rng.random(n) < c0
        mnar = ~complete & (rng.random(n) < eps / (1 - c0))
        mar = ~complete & ~mnar
        X_NA = X.copy()
        for mask, mech in ((mnar, "MNAR"), (mar, "MAR")):
            if mask.sum() == 0:
                continue
            X_NA[mask] = ampute(X[mask], prop=prop, patterns=self.patterns, mech=mech, random_state=rng)
        M = (~np.isnan(X_NA)).astype(int)
        return X_NA, M, complete, mnar, mar


# --------------------------------------------------------------------------
# helpers of the cancer / clustering notebooks
# --------------------------------------------------------------------------
def build_patterns(columns, pattern_defs):
    """mice::ampute convention: 0 = set to missing, 1 = stays observed.
    ``pattern_defs`` is a list of ``(missing_columns, freq)``."""
    rows, freqs = [], []
    for missing_cols, freq in pattern_defs:
        missing = set(missing_cols)
        rows.append([0 if c in missing else 1 for c in columns])
        freqs.append(freq)
    return pd.DataFrame(rows, columns=list(columns)), freqs


def mixed_ampute(X: pd.DataFrame, c0, eps, pattern_defs, seed=0, prop=0.999):
    """MAR amputation with a fraction ``eps`` of MNAR rows and a fraction
    ``c0`` of complete rows (from ``application_cancer.ipynb``)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    patterns_df, freq_list = build_patterns(X.columns, pattern_defs)
    complete = rng.random(n) < c0
    mnar = ~complete & (rng.random(n) < eps / (1 - c0))
    mar = ~complete & ~mnar
    out = X.to_numpy(dtype=float).copy()
    for mask, mech in ((mnar, "MNAR"), (mar, "MAR")):
        if mask.sum() == 0:
            continue
        out[mask] = ampute(out[mask], prop=prop, patterns=patterns_df.to_numpy(), freq=freq_list,
                           mech=mech, random_state=rng)
    return pd.DataFrame(out, columns=X.columns, index=X.index), complete, mnar, mar
