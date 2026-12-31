"""gmmmar: Gaussian-mixture density estimation directly on data with MAR missingness.

Main entry point::

    from gmmmar import fit_gmm_mar
    model = fit_gmm_mar(X_na, k_range=(1, 30), random_state=0)
"""
from .mixture import GaussianMixtureMAR, SingleMixture, fit_gmm_mar
from .ampute import AmputeMAR, ampute, mixed_ampute, build_patterns
from .data import DataGenerator, MissingDataGenerator, XUTransform, UtoM, random_gaussian_mixture
from .metrics import energy_distance, energy_distance_faster, sample_kde, true_quantile
from .motivating import MotivatingExample
from .propensity import NMMIPW, PropensityScoreEstimator, MotivatingExamplePSE, nmm_ipw_fast
from .estimation import ParametricEstimation
from .clustering import Clustering, entropy_combi

__version__ = "0.1.0"
