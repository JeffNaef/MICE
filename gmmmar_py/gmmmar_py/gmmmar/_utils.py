"""Small shared helpers: input conversion and random number generators."""
from __future__ import annotations

import numpy as np


def to_numpy(x, dtype=np.float64):
    """Convert numpy / pandas / torch / list input to a numpy array."""
    if x is None:
        return None
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu().numpy()
    elif hasattr(x, "to_numpy"):  # pandas
        x = x.to_numpy()
    return np.asarray(x, dtype=dtype)


def prepare_xm(X, M=None):
    """Return ``(X0, M)`` with missing entries of ``X0`` set to 0 and ``M`` a float 0/1 mask.

    ``M`` uses the convention of the original code: 1 = observed, 0 = missing.
    If ``M`` is omitted it is derived from the NaNs of ``X``. If both are given,
    any NaN in ``X`` is treated as missing as well.
    """
    X = np.atleast_2d(to_numpy(X))
    nan = np.isnan(X)
    if M is None:
        Mb = ~nan
    else:
        Mb = np.atleast_2d(to_numpy(M)).astype(bool) & ~nan
        if Mb.shape != X.shape:
            raise ValueError(f"X has shape {X.shape} but M has shape {Mb.shape}")
    X0 = np.where(Mb, X, 0.0)
    return X0, Mb.astype(np.float64)


def as_rng(random_state=None) -> np.random.Generator:
    """``None`` / int / SeedSequence / Generator -> ``np.random.Generator``."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def logsumexp(a, axis=None, keepdims=False):
    a = np.asarray(a)
    amax = np.max(a, axis=axis, keepdims=True)
    amax = np.where(np.isfinite(amax), amax, 0.0)
    out = np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True)) + amax
    if not keepdims:
        out = np.squeeze(out, axis=axis) if axis is not None else out.reshape(())
    return out
