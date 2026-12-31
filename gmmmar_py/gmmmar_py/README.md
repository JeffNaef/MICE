# gmmmar: Gaussian-mixture density estimation on data with MAR missingness (Python)

NumPy port of the MAR-v2 code (`src/*.py`, torch + rpy2). The estimator, its four covariance structures and
the BIC/AIC search over the number of components are unchanged; the code is now plain NumPy/SciPy, runs
without R, is reproducible from a seed, and is about 20x faster on the experiment sizes.

```
pip install -r requirements.txt
```

```python
from gmmmar import fit_gmm_mar
model = fit_gmm_mar(X_na, k_range=(1, 30), cov_type="uni_diag", random_state=0)  # array/DataFrame with NaNs
X_new, comp = model.sample(5000)          # synthetic complete data
X_imp = model.impute(X_na)                # one stochastic imputation (method="mean" for E[x_mis | x_obs])
model.logpdf(X_test)                      # log density, NaNs marginalised out
model.best_k, model.scores_               # chosen k and the BIC of every k that was tried
```

`notebooks/experiments.ipynb` recreates all experiments (motivating examples, density estimation,
parametric estimation, regression, propensity scores, breast-cancer application and clustering) and ends
with a template for new experiments. With `B = 10` it runs in about 10 minutes on 4 cores.

Tests: `python -m pytest tests` (set `MAR_V2_SRC=/path/to/MAR-v2/src` with torch installed to also compare
against the original torch code).

## Layout

| file | contents | original |
|---|---|---|
| `gmmmar/mixture.py` | `SingleMixture`, `GaussianMixtureMAR`, `fit_gmm_mar` | `gaussian_mixture.py` |
| `gmmmar/ampute.py` | `ampute` (Python `mice::ampute`), `AmputeMAR`, `mixed_ampute`, `build_patterns` | `ampute_mar.py`, `r_funcs.py`, cancer notebook |
| `gmmmar/data.py` | `XUTransform`, `DataGenerator`, `MissingDataGenerator`, `UtoM` | `xu_transform.py`, `data_generator.py`, `missing_data_generator.py` |
| `gmmmar/motivating.py` | `MotivatingExample` | `motivating_example.py` |
| `gmmmar/propensity.py` | `NMMIPW` (fit + predict), `PropensityScoreEstimator`, `MotivatingExamplePSE` | `propensity_score_estimator.py`, `r_funcs.py` |
| `gmmmar/estimation.py` | `ParametricEstimation` | `parametric_estimation.py` |
| `gmmmar/clustering.py` | `Clustering`, `entropy_combi` | `clustering.py` |
| `gmmmar/metrics.py` | energy distances, Hellinger distances, `true_quantile`, `sample_kde` | `metrics.py`, `utils.py`, density notebook |
| `gmmmar/experiments.py` | one job function + runner + plot per experiment | the notebooks |

Not ported: `flowgem.py` (only used in commented-out code), `converter.py` (R conversion), the plotting
helpers `plot`/`plot1` of `utils.py`.

## What changed

Same interface as before (class and method names, arguments, `M` with 1 = observed). Inputs can be numpy,
pandas or torch; outputs are numpy. `M` can be omitted and is then read from the NaNs. Every class and runner
takes a `seed`/`random_state`.

**Speed.** The E- and M-step are written as three matrix products on sufficient statistics instead of
`(N, K, D)` einsum tensors, all `n_init` restarts run as one batch, and EM stops when the average
log-likelihood changes by less than `tol`. On the regression data (n = 2000, d = 20, k in 1..20) the
original takes 74 s and the port 3.7 s, with the same BIC values. The cancer fit with k in 1..500 takes
about 6 s. `NMMIPW` uses SLSQP with analytic gradients: 0.1 s instead of 40-90 s per fit, with the same
or a better optimum than COBYLA (`solver="cobyla"` keeps the old optimiser).

**No R.** `mice::ampute` is re-implemented (candidates, standardised weighted sum scores, logistic
probabilities with the shift solved for `prop`, all four types, MCAR/MAR/MNAR). Missingness rates and the
dependence on the data match mice 3.16 to within Monte-Carlo error (`tests/data/r_ampute_reference.*`).
NMMIPW's prediction on new data (`predict_prop`) is in Python too.

**Bugs fixed**

| where | problem | effect |
|---|---|---|
| `GaussianMixtureMAR.impute` | drew `mu + var * z` instead of `mu + sqrt(var) * z` | imputed values had the wrong spread (too wide when var > 1, too narrow when var < 1) |
| `nmm_ipw_fast` | start value `log(1/M)` is infeasible for more than 3 patterns; COBYLA stayed infeasible | on the parametric-estimation data every propensity came out as -3.88, was clipped to `eps`, so NMMIPW was really an unweighted complete-case estimate |
| `_search_k` | when rounding made `c == d`, `lo` moved past `k_min` without fitting it | e.g. `k = 1` was never tried even when it had the best BIC |
| `k_range=(0, ...)` | a mixture with 0 components crashes | `k_min` is clamped to 1 |
| `fit` | `_k_cache` was never cleared | fitting the same object on new data returned the old models |
| `_initialize` | `len(bool_mask) == 0` is never true | crash without complete rows; now falls back to mean-filled rows |
| convergence | `abs(ll - prev) < 1e-6` on the float32 *sum* over rows | practically always ran all `max_iter` iterations |
| `best_ll` | log-likelihood from before the last M-step | now scored on the returned parameters |
| `log_prob_x(X, cols)` | `cols` ignored when `X` had all columns | marginal densities were joint densities |
| `AmputeMAR.ampute` | R's seed reset to the same value on every call | all Monte-Carlo replicates got the same candidate patterns |
| `Clustering.cluster_through_centers` | used `np` without importing numpy | crashed |
| `which_cluster` | argmax of component densities without the weights | now the posterior argmax |
| `energy_distance_faster` | within-sample terms normalised by `len(X)` for both samples | wrong when the sizes differ (not the case in the experiments) |
| `sample_kde(bandwidth="cv")` | `KFold` not imported | crashed |
| `get_Xtest_cond_x1` | wrong shape for the third column | crashed for d = 3 |
| `linear_regression` | `propensity_score == None` on a tensor | crashed for `method="ipw"` |
| empty components | a component coordinate without observed mass collapsed to mean 0 | keeps its previous value |
| `_copula_flowgem` (unused) | solved the quadratic with `U1` instead of a fresh uniform | `U2` was a function of `U1` |

**Other choices.** The initial covariance is the observed variance of each column instead of 1 (identical
for standardised data, more robust otherwise). `ParametricEstimation` caches each propensity score per
data set.
