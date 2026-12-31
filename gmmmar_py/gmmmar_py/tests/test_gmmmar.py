import math
import os

import numpy as np
import pytest

from gmmmar import (AmputeMAR, GaussianMixtureMAR, MissingDataGenerator, MotivatingExamplePSE, NMMIPW,
                    SingleMixture, ampute, fit_gmm_mar)

HERE = os.path.dirname(__file__)


def _data(seed=0, N=500, D=6):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D)) * np.arange(1, D + 1) + np.arange(D)
    M = (rng.random((N, D)) > 0.3).astype(float)
    M[:, -1] = 1
    return X, M


# --------------------------------------------------------------- mixture
def _ref_e(X, M, pi, mu, cov):
    """Literal numpy transcription of the torch E-step."""
    from scipy.special import logsumexp
    diff = (X[:, None, :] - mu[None]) * M[:, None, :]
    lp = -0.5 * (M[:, None, :] * math.log(2 * math.pi) + np.log(cov)[None] * M[:, None, :] + diff**2 / cov[None])
    w = lp.sum(2) + np.log(pi)
    ln = logsumexp(w, 1, keepdims=True)
    return ln.sum(), np.exp(w - ln)


def _ref_m(X, M, resp, ct, eps=1e-6, reg=1e-6):
    """Literal numpy transcription of the torch M-step."""
    K, D = resp.shape[1], X.shape[1]
    Nk = resp.sum(0)
    pi = Nk / (Nk.sum() + eps)
    NkM = np.einsum("nk,nd->kd", resp, M)
    mu = np.einsum("nk,nd,nd->kd", resp, M, X) / (NkM + eps)
    diff = X[:, None, :] - mu[None]
    cov = np.einsum("nk,nd,nkd,nkd->kd", resp, M, diff, diff)
    if ct == "diag":
        cov /= NkM + eps
    if ct == "id":
        cov = np.repeat((cov.sum(1) / (NkM.sum(1) + eps))[:, None], D, 1)
    if ct == "uni_diag":
        cov = np.repeat((cov.sum(0) / (NkM.sum(0) + eps))[None], K, 0)
    if ct == "uni_id":
        cov = np.full((K, D), cov.sum() / (NkM.sum() + eps))
    return pi, mu, cov + reg


@pytest.mark.parametrize("ct", ["diag", "id", "uni_diag", "uni_id"])
def test_em_matches_original_algorithm(ct):
    X, M = _data()
    X0 = X * M
    K = 4
    sm = SingleMixture(K, ct)
    a = (np.full(K, 1 / K), X[:K].copy(), np.ones((K, X.shape[1])))
    b = tuple(p[None] for p in a)
    for _ in range(10):
        lla, ra = _ref_e(X0, M, *a)
        a = _ref_m(X0, M, ra, ct)
        llb, rb = sm._e_step_batch(X0, M, *b)
        b = sm._m_step_batch(X0, M, rb, b[1], b[2])
        assert abs(lla - llb[0]) < 1e-8
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y[0], rtol=1e-9, atol=1e-10)


def test_against_torch_original_if_available():
    torch = pytest.importorskip("torch")
    src = os.environ.get("MAR_V2_SRC")
    if not src or not os.path.isdir(src):
        pytest.skip("set MAR_V2_SRC to the original src/ folder to compare")
    import sys
    sys.path.insert(0, src)
    import gaussian_mixture as orig
    X, M = _data(1, N=800)
    torch.manual_seed(0)
    go = orig.GaussianMixtureMAR(k_range=(1, 6), n_init=10).fit(torch.tensor(X), torch.tensor(M, dtype=torch.float32))
    g = GaussianMixtureMAR((1, 6), n_init=10, random_state=0).fit(X, M)
    for k, v in go._k_cache.items():  # same BIC for every k both versions fitted
        assert abs(float(v[0]) - g.scores_[k]) / abs(g.scores_[k]) < 1e-3
    # the original golden-section search never tries k = 1 here (rounding bug),
    # although it has the best BIC; the port does try it
    assert 1 not in go._k_cache and g.best_k == 1


def test_recovers_two_clusters_with_missing_values():
    rng = np.random.default_rng(1)
    N = 3000
    z = rng.random(N) < 0.4
    X = np.where(z[:, None], 3.0, -2.0) + rng.standard_normal((N, 3)) * 0.5
    Xna = X.copy()
    Xna[rng.random((N, 3)) < 0.25] = np.nan
    Xna[:, 2] = X[:, 2]
    g = fit_gmm_mar(Xna, k_range=(1, 6), cov_type="diag", random_state=0)
    assert g.best_k == 2
    order = np.argsort(g.means_[:, 0])
    np.testing.assert_allclose(g.means_[order], [[-2] * 3, [3] * 3], atol=0.1)
    np.testing.assert_allclose(np.sort(g.weights_), [0.4, 0.6], atol=0.03)
    np.testing.assert_allclose(g.covariances_, 0.25, atol=0.04)


def test_impute_keeps_observed_and_has_right_spread():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((4000, 3)) * [1.0, 3.0, 0.5]
    Xna = X.copy()
    Xna[rng.random(4000) < 0.5, 1] = np.nan
    g = fit_gmm_mar(Xna, k_range=1, random_state=0)
    Xi = g.impute(Xna, random_state=1)
    obs = ~np.isnan(Xna)
    np.testing.assert_array_equal(Xi[obs], Xna[obs])
    # the torch version used the variance as sd: spread would be 9 instead of 3
    assert abs(Xi[~obs[:, 1], 1].std() - 3.0) < 0.15
    Xm = g.impute(Xna, method="mean")
    assert np.allclose(Xm[~obs[:, 1], 1], g.means_[0, 1])


def test_marginal_density_and_nan_handling():
    X, M = _data(3)
    g = GaussianMixtureMAR((1, 4), random_state=0).fit(X, M)
    Xt = X[:5]
    a = g.log_prob_x(Xt[:, [0, 2]], cols=[0, 2])
    b = g.log_prob_x(Xt, cols=[0, 2])
    Xn = Xt.copy()
    Xn[:, [1, 3, 4, 5]] = np.nan
    c = g.logpdf(Xn)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a, c)
    # marginal of a 1-d mixture integrates to one
    grid = np.linspace(-30, 30, 20001)[:, None]
    dens = np.exp(g.log_prob_x(grid, cols=[0]))
    assert abs(dens.sum() * (grid[1, 0] - grid[0, 0]) - 1) < 1e-4


def test_k_zero_and_refit():
    X, M = _data(4)
    g = GaussianMixtureMAR((0, 3), random_state=0)
    g.fit(X, M)
    assert g.best_k >= 1
    X2 = X * 10 + 100
    g.fit(X2, M)  # the cache must not hold the old fits
    assert abs(g.means_.mean() - X2[M > 0].mean()) < 20


def test_reproducible():
    X, M = _data(5)
    a = GaussianMixtureMAR((1, 5), random_state=7).fit(X, M)
    b = GaussianMixtureMAR((1, 5), random_state=7).fit(X, M)
    np.testing.assert_array_equal(a.means_, b.means_)


# ---------------------------------------------------------------- ampute
def test_ampute_matches_R_mice():
    """Reference numbers from tests/data/r_ampute_reference.R (mice 3.16, 40 seeds)."""
    import pandas as pd
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((4000, 4))
    Z[:, 1] += 0.7 * Z[:, 0]
    Z[:, 3] = np.exp(Z[:, 3] / 2)
    ref = pd.read_csv(os.path.join(HERE, "data", "r_ampute_reference.csv")).to_numpy()
    pat = np.array([[0, 1, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1]])
    i = 0
    for mech in ["MAR", "MNAR"]:
        for t in ["RIGHT", "MID", "TAIL", "LEFT"]:
            out = []
            for r in range(40):
                A = np.isnan(ampute(Z, prop=0.6, patterns=pat, freq=[.5, .3, .2], mech=mech, type=t, random_state=r))
                inc = A.any(1)
                out.append([inc.mean(), A[:, 0].mean(), A[:, 1].mean(), A[:, 2].mean(), Z[inc, 3].mean(),
                            Z[~inc, 3].mean(), Z[inc, 0].mean(), Z[inc, 1].mean()])
            np.testing.assert_allclose(np.mean(out, 0), ref[i], atol=0.02)
            i += 1


def test_ampute_mar_keeps_last_column_and_prop():
    am = AmputeMAR(n=3000, d=6, n_pat=4, seed=1)
    X = np.random.default_rng(0).standard_normal((3000, 6))
    Xna, M = am.ampute(X)
    assert M[:, -1].all()
    n_pats = len(am.patterns)
    assert abs((M == 0).any(1).mean() - n_pats / (n_pats + 1)) < 0.03


# ------------------------------------------------------------ propensity
def test_nmmipw_horvitz_thompson_and_solvers_agree():
    mdg = MissingDataGenerator(n=600, d=4, n_pat=3, seed=2, distr="normal")
    X = mdg.get_X()
    Xna, M = mdg.ampute(X)
    a = NMMIPW(sigma_grid=[1e-5]).fit(Xna)
    assert (a.prop_ > 0).all()
    assert abs((1 / a.prop_).sum() / len(X) - 1) < 0.05
    b = NMMIPW(sigma_grid=[1e-5], solver="cobyla", maxeval=20000).fit(Xna)
    assert a.objective_ <= b.objective_ + 1e-4
    np.testing.assert_allclose(a.predict(Xna[M.all(1) == 1]), a.prop_)


def test_gmm_propensity_close_to_truth():
    pse = MotivatingExamplePSE(n=4000, d=2, seed=0)
    Xt = pse.get_X()
    err = np.abs(pse.estimate_propensity_score_gmm(Xt) - pse.true_score_motivating_example_mar(Xt))
    assert err.mean() < 0.06
