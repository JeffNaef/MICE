"""Experiment runners and plots used by ``notebooks/experiments.ipynb``.

Every runner takes ``B`` (Monte-Carlo replicates), ``n_jobs`` (joblib) and a
``seed``; replicate b always gets the same child seed, so results are
reproducible whatever the number of workers. To add an experiment, write a
``job(..., seed)`` function returning numbers and call ``run_parallel``.
"""
from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ._utils import as_rng, to_numpy
from .ampute import AmputeMAR, mixed_ampute
from .clustering import entropy_combi
from .data import DataGenerator, MissingDataGenerator, random_gaussian_mixture
from .estimation import ParametricEstimation
from .metrics import energy_distance_faster, sample_kde, true_quantile
from .mixture import GaussianMixtureMAR
from .motivating import MotivatingExample
from .propensity import MotivatingExamplePSE

PALETTE = {"gen": "#2a6fb0", "imp": "#e08a2c", "kde": "#b23a48", "nmm": "#c0392b", "gmm": "#7b4fa0",
           "truth": "#2e8b57"}


def child_seeds(seed, k):
    return np.random.SeedSequence(seed).spawn(k)


def run_parallel(job: Callable, tasks: list, n_jobs=-1, progress=False):
    """Run ``job(**task)`` for every dict in ``tasks`` in parallel, in order."""
    it = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(job)(**t) for t in tasks)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, total=len(tasks))
        except ImportError:
            pass
    return list(it)


def _style_box(bp, colors):
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
        patch.set_edgecolor(c)
    for med in bp["medians"]:
        med.set_color("#222222")
        med.set_linewidth(1.6)


# =========================================================================
# 1. Density estimation (density_estimation.ipynb)
# =========================================================================
def make_density_generator(distr="logistic", n=2000, d=20, n_pat=5, k=20, seed=1):
    """``MissingDataGenerator`` as in the notebook; for ``gaussian_mixture`` a
    random mixture with ``k`` components is drawn from ``seed``."""
    if distr == "gaussian_mixture":
        mu, sigma, pi = random_gaussian_mixture(k, d, seed=seed)
        return MissingDataGenerator(n=n, d=d, n_pat=n_pat, seed=seed, distr=distr, mu=mu, sigma=sigma, pi=pi)
    return MissingDataGenerator(n=n, d=d, n_pat=n_pat, seed=seed, distr=distr)


def density_job(mdg, eps, k_range, seed, cov_type="uni_diag", c0=0.01):
    """One replicate: energy distance between a test sample and a sample from
    the estimate. ``eps=None`` is the KDE baseline fitted on complete data."""
    rng = as_rng(seed)
    X = mdg.get_X(rng)
    Xtest = mdg.get_X(rng)
    n = X.shape[0]
    if eps is None:
        Xtilde = sample_kde(X, n, bandwidth="scott", random_state=rng)
    else:
        Xna, _ = mdg.get_M_ampute_eps(X, eps=eps, c0=c0, random_state=rng)
        model = GaussianMixtureMAR(k_range=k_range, cov_type=cov_type, random_state=rng.spawn(1)[0]).fit(Xna)
        Xtilde = model.sample(n, random_state=rng)[0]
    return energy_distance_faster(Xtest, Xtilde, scale=True)


def run_density_experiment(distr="logistic", n=2000, d=20, n_pat=5, k_range=(15, 25),
                           eps_vals=(None, 0.0, 0.1, 0.5, 0.9), B=50, n_jobs=-1, seed=1, k=20, **job_kw):
    """Returns an array (B, len(eps_vals)) of scaled energy distances."""
    mdg = make_density_generator(distr, n, d, n_pat, k, seed)
    seeds = child_seeds(seed, B * len(eps_vals))
    tasks = [dict(mdg=mdg, eps=e, k_range=k_range, seed=seeds[b * len(eps_vals) + j], **job_kw)
             for b in range(B) for j, e in enumerate(eps_vals)]
    return np.asarray(run_parallel(density_job, tasks, n_jobs)).reshape(B, len(eps_vals))


def plot_density_results(results, eps_vals, title=None, ax=None):
    """Boxplots per eps, KDE baseline (column with eps=None) as a line."""
    eps_vals = list(eps_vals)
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    if None in eps_vals:
        j = eps_vals.index(None)
        ax.axhline(results[:, j].mean(), color=PALETTE["kde"], lw=2.5,
                   label=f"KDE on complete data (mean = {results[:, j].mean():.3g})", zorder=3)
    cols = [j for j, e in enumerate(eps_vals) if e is not None]
    bp = ax.boxplot(results[:, cols], tick_labels=[eps_vals[j] for j in cols], patch_artist=True, showfliers=False)
    _style_box(bp, [PALETTE["gen"]] * len(cols))
    ax.set_xlabel(r"MNAR contamination $\varepsilon$")
    ax.set_ylabel("Energy distance (scaled)")
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend()
    if title:
        ax.set_title(title)
    return ax


# =========================================================================
# 2. Motivating examples (motivating_examples.ipynb)
# =========================================================================
def run_motivating_examples(B=50, n=2000, d=2, eps_range=np.arange(0.0, 1.0, 0.1), n_jobs=-1, seed=1,
                            model_k=(1, 10)):
    """dict type -> results. 'mar'/'mar_like': DataFrame (B rows, 8 metrics);
    'mnar': array (len(eps_range), B, 8)."""
    res = {}
    for i, t in enumerate(("mar", "mar_like", "mnar")):
        me = MotivatingExample(type=t, n=n, d=d, B=B, n_jobs=n_jobs, model_k=model_k, seed=[seed, i])
        res[t] = me.evaluate() if t != "mnar" else me.evaluate_eps_mnar(eps_range)
    return res


def plot_motivating_quantiles(res, p=0.1, eps_range=np.arange(0.0, 1.0, 0.1)):
    """Estimated p-quantile of X1 by generation / imputation, three panels."""
    from scipy.stats import norm
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True, constrained_layout=True)
    panels = [("mar", "MAR"), ("mar_like", "MAR-like MNAR"), ("mnar", r"MAR with $\varepsilon$-MNAR contamination")]
    for ax, (t, title) in zip(axes, panels):
        if t == "mnar":
            data = res[t][:, :, 0].T
            bp = ax.boxplot(data, tick_labels=np.round(eps_range, 1), patch_artist=True, showfliers=False)
            _style_box(bp, [PALETTE["gen"]] * data.shape[1])
            ax.set_xlabel(r"$\varepsilon$ (generation)")
        else:
            data = res[t][["qx1_gen", "qx1_imp"]].to_numpy()
            bp = ax.boxplot(data, tick_labels=["Generation", "Imputation"], patch_artist=True, showfliers=False,
                            widths=0.35)
            _style_box(bp, [PALETTE["gen"], PALETTE["imp"]])
        ax.axhline(norm.ppf(p), color=PALETTE["truth"], ls="--", lw=1.8, label="Truth")
        ax.set_title(title)
        ax.grid(axis="y", ls="--", alpha=0.5)
    axes[0].set_ylabel(f"Estimated {p} quantile of $X_1$")
    axes[0].legend()
    return fig, axes


# =========================================================================
# 3. Parametric estimation (parametric_estimation.ipynb)
# =========================================================================
def parametric_job(mdg, seed, eps=1e-2, var_index=0, p=0.1, k_range=(1, 20)):
    """Quantile of X_var_index and mean vector by GMM-IPW, NMMIPW and generation."""
    rng = as_rng(seed)
    X = mdg.get_X(rng)
    Xna, M = mdg.ampute(X, random_state=rng)
    pe = ParametricEstimation(X=Xna, k_range=k_range, random_state=rng.spawn(1)[0])
    ps_gmm = pe._propensity_score_Xc("gmm", eps=eps)
    ps_nmm = pe._propensity_score_Xc("nmm", eps=eps)
    qs = (pe.quantile_by_ipw(var_index, p, ps_gmm), pe.quantile_by_ipw(var_index, p, ps_nmm),
          pe.quantile_by_generation(var_index, p))
    ms = np.stack([pe.mean_by_ipw(ps_gmm), pe.mean_by_ipw(ps_nmm), pe.mean_by_generation()])
    return qs, ms


def run_parametric_experiment(distr="logistic", n=2000, d=20, n_pat=5, B=50, n_jobs=-1, seed=1, **job_kw):
    """Returns (quantiles (B, 3), mean RMSE (B, 3)); columns GMM-IPW, NMMIPW, Generation.
    The true mean is 0 for every margin used here, so RMSE = ||mean||/sqrt(d)."""
    mdg = MissingDataGenerator(n=n, d=d, n_pat=n_pat, seed=seed, distr=distr)
    seeds = child_seeds(seed, B)
    out = run_parallel(parametric_job, [dict(mdg=mdg, seed=s, **job_kw) for s in seeds], n_jobs)
    q = np.array([o[0] for o in out])
    rmse = np.array([np.sqrt(np.mean(o[1] ** 2, axis=-1)) for o in out])
    return q, rmse


def plot_parametric_results(q, rmse, truth_q, p=0.1):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    labels = ["GMM-IPW", "NMMIPW", "Generation"]
    colors = [PALETTE["gmm"], PALETTE["nmm"], PALETTE["gen"]]
    for ax, data in zip(axes, (q, rmse)):
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.35, showfliers=False)
        _style_box(bp, colors)
        ax.grid(axis="y", ls=":", alpha=0.6)
    axes[0].axhline(truth_q, color=PALETTE["truth"], ls="--", lw=1.8, label="Truth")
    axes[0].set_title(rf"{p} quantile of $X_1$")
    axes[0].legend(frameon=False)
    axes[1].set_title("RMSE of the mean vector")
    return fig, axes


# =========================================================================
# 4. Regression (regression.ipynb)
# =========================================================================
class DataGeneratorXY:
    """Y = coef[0] + X @ coef[1:] + error, returned as [Y, X] (Y first because
    amputation keeps the last column observed)."""

    def __init__(self, coef_true, sample_error: Callable, data_generator_X: DataGenerator):
        self.coef_true = np.asarray(coef_true, float)
        self.sample_error = sample_error
        self.data_generator_X = data_generator_X

    def sample_truth(self, n, d, random_state=None):
        rng = as_rng(random_state)
        X = self.data_generator_X.sample_truth(n, d - 1, random_state=rng)
        Y = self.coef_true[0] + X @ self.coef_true[1:] + self.sample_error(n, rng)
        return np.column_stack([Y, X])


class XYMGenerator:
    """Pairs a data generator with the 'ampute' MAR mechanism (``XYM_gen``)."""

    def __init__(self, n, d, data_generator, n_pat, seed=1):
        self.n, self.d = n, d
        self.data_generator = data_generator
        self.amputemar = AmputeMAR(n, d, n_pat, seed=seed)

    def get_X(self, random_state=None):
        return self.data_generator.sample_truth(self.n, self.d, random_state=random_state)

    def get_M(self, X, random_state=None):
        return self.amputemar.ampute(X, random_state=random_state)[1]


def make_regression_setup(motexp=True, n=2000, d=20, distr="logistic", Ycol=0, n_pat=5, seed=1):
    """Returns (generator, coef_true, Ycol) for the settings of the notebook.

    ``motexp=True``: motivating example (X1 regressed on the others, true
    coefficients (0, 0.7, 0, ...)). Otherwise ``Ycol='new'`` adds a linear
    response with random coefficients, an int regresses that column of a
    ``distr`` sample on the others."""
    if motexp:
        return MotivatingExample(type="mar", n=n, d=d, seed=seed), np.array([0, 0.7] + [0] * (d - 2)), 0
    if distr == "gaussian_mixture":
        mu, sigma, pi = random_gaussian_mixture(20, d, seed=seed)
        dg = DataGenerator(distr=distr, mu=mu, sigma=sigma, pi=pi, seed=seed)
    else:
        dg = DataGenerator(distr=distr, seed=seed)
    if Ycol == "new":
        coef = as_rng(seed).choice([0, 0.5, -0.5, 2, -2], size=d + 1)
        dgxy = DataGeneratorXY(coef, lambda m, rng: np.sqrt(0.5) * rng.standard_normal(m), dg)
        return XYMGenerator(n, d + 1, dgxy, n_pat, seed), coef, 0
    coef = np.array([0, 0.7] + [0] * (d - 2)) if (distr.casefold() == "logistic" and Ycol == 0) else None
    return XYMGenerator(n, d, dg, n_pat, seed), coef, Ycol


def regression_job(generator, seed, Ycol=0, eps=1e-2, methods=("generation", "imputation", "complete-case",
                                                                  "nmmipw", "gmm_ipw"), k_range=(1, 20)):
    rng = as_rng(seed)
    X = generator.get_X(rng)
    M = generator.get_M(X, random_state=rng)
    pe = ParametricEstimation(X=X, M=M, k_range=k_range, random_state=rng.spawn(1)[0])
    test = generator.get_X(rng)
    keep = np.arange(test.shape[1]) != Ycol % test.shape[1]
    out = {}
    for m in methods:
        lr = pe.linear_regression(Ycol=Ycol, method=m, eps=eps)
        out[m] = (np.concatenate(([lr.intercept_], lr.coef_)), float(np.mean((lr.predict(test[:, keep]) - test[:, Ycol]) ** 2)))
    return out


def run_regression_experiment(B=50, n_jobs=-1, seed=1, **setup_kw):
    """Returns (results, coef_true): results is a list of {method: (coef, test MSE)}."""
    job_kw = {k: setup_kw.pop(k) for k in ("eps", "methods", "k_range") if k in setup_kw}
    gen, coef, Ycol = make_regression_setup(seed=seed, **setup_kw)
    seeds = child_seeds(seed, B)
    res = run_parallel(regression_job, [dict(generator=gen, seed=s, Ycol=Ycol, **job_kw) for s in seeds], n_jobs)
    return res, coef


METHOD_NAMES = {"generation": "Generation", "imputation": "Imputation", "complete-case": "Fully obs.",
                "nmmipw": "NMMIPW", "gmm_ipw": "GMM-IPW", "complete": "Complete data"}


def plot_regression_results(results, coef_true=None, n_coef=2, coef_names=("Intercept", "Coefficient of $X_2$")):
    methods = list(results[0].keys())
    coefs = {m: np.array([r[m][0] for r in results]) for m in methods}
    mse = pd.DataFrame({METHOD_NAMES.get(m, m): [r[m][1] for r in results] for m in methods})
    ncol = n_coef + 1
    fig, axes = plt.subplots(1, ncol, figsize=(5 * ncol, 3.8), constrained_layout=True)
    colors = plt.cm.tab10(np.arange(len(methods)) % 10)
    labels = [METHOD_NAMES.get(m, m) for m in methods]
    for j in range(n_coef):
        bp = axes[j].boxplot([coefs[m][:, j] for m in methods], tick_labels=labels, patch_artist=True, showfliers=False)
        _style_box(bp, colors)
        if coef_true is not None:
            axes[j].axhline(coef_true[j], color="red", ls="--", lw=1.2, label="Truth")
            axes[j].legend()
        axes[j].set_title(coef_names[j] if j < len(coef_names) else f"Coef {j}")
    bp = axes[-1].boxplot(np.sqrt(mse.to_numpy()), tick_labels=labels, patch_artist=True, showfliers=False)
    _style_box(bp, colors)
    axes[-1].set_title("RMSE on test data")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", ls="--", alpha=0.5)
    return fig, axes


# =========================================================================
# 5. Propensity scores (propensity_score.ipynb)
# =========================================================================
def propensity_job(seed, n=5000, d=2, model_k=(1, 10)):
    """MAE and RMSE of the GMM and NMMIPW propensity scores against the truth."""
    pse = MotivatingExamplePSE(d=d, n=n, model_k=model_k, seed=seed)
    Xtest = pse.get_X()
    pst = pse.true_score_motivating_example_mar(Xtest)
    psg = pse.estimate_propensity_score_gmm(Xtest)
    psn = pse.estimate_propensity_score_nmm(Xtest)
    return (np.mean(np.abs(psg - pst)), np.mean(np.abs(psn - pst)),
            np.sqrt(np.mean((psg - pst) ** 2)), np.sqrt(np.mean((psn - pst) ** 2)))


def run_propensity_experiment(B=100, n_jobs=-1, seed=1, **job_kw):
    """Returns DataFrame with columns mae_gmm, mae_nmm, rmse_gmm, rmse_nmm."""
    res = run_parallel(propensity_job, [dict(seed=s, **job_kw) for s in child_seeds(seed, B)], n_jobs)
    return pd.DataFrame(res, columns=["mae_gmm", "mae_nmm", "rmse_gmm", "rmse_nmm"])


def plot_propensity_errors(df):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), constrained_layout=True)
    for ax, k in zip(axes, ("mae", "rmse")):
        bp = ax.boxplot(df[[f"{k}_gmm", f"{k}_nmm"]].to_numpy(), tick_labels=["GMM", "NMM"], patch_artist=True,
                        widths=0.3, showfliers=False)
        _style_box(bp, [PALETTE["gmm"], PALETTE["nmm"]])
        ax.set_title(f"{k.upper()} of the propensity score")
        ax.grid(axis="y", ls="--", alpha=0.5)
    return fig, axes


def compute_propensity_scores(pse, X1s=(-0.5, 0.0, 0.5), ntest=2000):
    """Scores along X2 | X1 = x1 for fixed values of X1."""
    out = []
    for x1 in X1s:
        X1 = np.full(ntest, float(x1))
        X2 = pse._conditional(X1)
        Xt = np.column_stack([X1, X2] + ([] if pse.d == 2 else [np.zeros((ntest, pse.d - 2))]))
        out.append(dict(x1=x1, x2=X2, gmm=pse.estimate_propensity_score_gmm(Xt),
                        nmm=pse.estimate_propensity_score_nmm(Xt), true=pse.true_score_motivating_example_mar(Xt)))
    return out


def plot_propensity_scores(results):
    styles = {"gmm": dict(label="GMM", marker="*", color=PALETTE["gmm"]),
              "nmm": dict(label="NMM", marker="x", color=PALETTE["nmm"]),
              "true": dict(label="Truth", marker="o", color=PALETTE["truth"])}
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.2), constrained_layout=True)
    for res, ax in zip(results, np.atleast_1d(axes)):
        for key, s in styles.items():
            ax.scatter(res["x2"], res[key], s=6, marker=s["marker"], c=s["color"], label=s["label"])
        ax.set_title(r"$P(M=\mathbf{1} \mid X_2=x_2,\ X_1=$" + f"{res['x1']})")
        ax.set_xlabel("$x_2$")
    np.atleast_1d(axes)[0].set_ylabel("Propensity score")
    np.atleast_1d(axes)[0].legend(markerscale=3)
    return fig, axes


# =========================================================================
# 6./7. Breast-cancer application (application_cancer.ipynb, clustering.ipynb)
# =========================================================================
def cancer_pattern_defs(cols, with_target=False):
    """Missingness patterns of the cancer notebooks: (missing columns, freq)."""
    worst = [c for c in cols if c.startswith("worst")]
    err = [c for c in cols if c.endswith("error")]
    size = [c for c in cols if any(s in c for s in ("radius", "area", "perimeter"))]
    if with_target:
        return [(["mean radius", "mean perimeter", "mean area"], 0.15),
                (["mean compactness", "mean concavity", "mean concave points"], 0.15),
                (worst, 0.20), (err, 0.20), (size, 0.2), (["target"], 0.1)]
    return [(["mean radius", "mean perimeter", "mean area"], 0.2),
            (["mean compactness", "mean concavity", "mean concave points"], 0.2),
            (worst, 0.20), (err, 0.20), (size, 0.2)]


def nndr(df_synthetic, df_true):
    """5th percentiles of the distance to closest record (DCR) and of the
    nearest-neighbour distance ratio (NNDR) of the true rows to the synthetic
    rows (vectorised version of the notebook's privacy metric)."""
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(df_true)
    D = cdist(sc.transform(df_true), sc.transform(df_synthetic))
    two = np.partition(D, 1, axis=1)[:, :2]
    first, second = two[:, 0], two[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(second > 0, first / second, 0.0)
    return np.percentile(first, 5), np.percentile(ratio, 5)


def cancer_classification_job(Xy_train, X_test, y_test, c0, eps, pattern_defs, B=50, seed=0,
                              k_range=(1, 500), cov_type="diag", n_init=20):
    """Ampute (MAR + eps MNAR), fit the mixture, then B times generate /
    impute a training set, fit a random forest and record test accuracy and NNDR."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    rng = as_rng(seed)
    Xy_amp, *_ = mixed_ampute(Xy_train, c0=c0, eps=eps, seed=seed, pattern_defs=pattern_defs)
    gmm = GaussianMixtureMAR(k_range=k_range, cov_type=cov_type, n_init=n_init, random_state=rng.spawn(1)[0]).fit(Xy_amp)
    out = []
    for _ in range(B):
        for method in ("gen", "imp"):
            new = gmm.sample(len(Xy_train), random_state=rng)[0] if method == "gen" else gmm.impute(Xy_amp, random_state=rng)
            new = pd.DataFrame(new, columns=Xy_train.columns)
            clf = RandomForestClassifier(random_state=int(rng.integers(2**31)))
            clf.fit(new.drop(columns="target"), (new["target"] > 0.5).astype(int))
            out.append(dict(eps=eps, method=method, clf_accu=accuracy_score(y_test, clf.predict(X_test)),
                            nndr=nndr(new, Xy_train)[1], k=gmm.best_k))
    return out


def pca_linearsep(X_train, y_train, X_test, y_test):
    """PCA (2 components) on standardised data + linear SVM on the PCs."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    sc = StandardScaler().fit(X_train)
    pca = PCA(n_components=2).fit(sc.transform(X_train))
    pcs = pca.transform(sc.transform(X_train))
    svc = LinearSVC(C=1.0, max_iter=10000).fit(pcs, y_train)
    acc = accuracy_score(y_test, svc.predict(pca.transform(sc.transform(X_test))))
    w, b = svc.coef_[0], svc.intercept_[0]
    return pcs, -w[0] / w[1], -b / w[1], acc


def cancer_pca_job(X_train, y_train, X_test, y_test, c0, eps, pattern_defs, B=5, seed=0, k_range=(1, 500),
                   cov_type="diag", n_init=20):
    rng = as_rng(seed)
    X_amp, *_ = mixed_ampute(X_train, c0=c0, eps=eps, seed=seed, pattern_defs=pattern_defs)
    gmm = GaussianMixtureMAR(k_range=k_range, cov_type=cov_type, n_init=n_init, random_state=rng.spawn(1)[0]).fit(X_amp)
    out = []
    for _ in range(B):
        X_imp = pd.DataFrame(gmm.impute(X_amp, random_state=rng), columns=X_train.columns)
        pcs, slope, intercept, acc = pca_linearsep(X_imp, y_train, X_test, y_test)
        out.append(dict(pcs=pcs, labels=np.asarray(y_train), slope=slope, intercept=intercept, acc=acc))
    return out


def cluster_kmeans(X, y):
    """Accuracy (best label matching), silhouette and ARI of 2-means on standardised X."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, confusion_matrix, silhouette_score
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    lab = KMeans(2, n_init=50, random_state=0).fit_predict(Xs)
    cm = confusion_matrix(y, lab)
    r, c = linear_sum_assignment(-cm)
    return cm[r, c].sum() / cm.sum(), silhouette_score(Xs, lab), adjusted_rand_score(y, lab)


def cancer_kmeans_job(X, y, c0, eps, pattern_defs, B=50, seed=0, k_range=(1, 500), cov_type="diag", n_init=20):
    rng = as_rng(seed)
    X_amp, *_ = mixed_ampute(X, c0=c0, eps=eps, seed=seed, pattern_defs=pattern_defs)
    gmm = GaussianMixtureMAR(k_range=k_range, cov_type=cov_type, n_init=n_init, random_state=rng.spawn(1)[0]).fit(X_amp)
    out = []
    for _ in range(B):
        acc, sil, ari = cluster_kmeans(gmm.impute(X_amp, random_state=rng), y)
        out.append(dict(eps=eps, accuracy=acc, silhouette_score=sil, adjusted_rand_score=ari))
    return out


def plot_pca_svc(ax, title, pcs, labels, slope, intercept, acc, xlims=(-7, 15), ylims=(-12, 14)):
    pcs = np.array(pcs, copy=True)
    if slope < 0:  # flip the second PC so that all panels have the same orientation
        pcs[:, 1] *= -1
        slope, intercept = -slope, -intercept
    labels = np.asarray(labels)
    ax.scatter(*pcs[labels == 0].T, s=10, color="#DC3220", label="Malignant")
    ax.scatter(*pcs[labels == 1].T, s=10, color="#005AB5", label="Benign")
    xs = np.array(xlims)
    ax.plot(xs, slope * xs + intercept, "k--", label="Linear SVM")
    ax.set_xlim(*xlims)
    ax.set_ylim(*ylims)
    ax.set_title(f"{title}\nAcc: {acc * 100:.2f}%")
