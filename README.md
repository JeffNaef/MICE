# A missing guarantee for MICE: population-level convergence with nonparametric conditionals

Code to reproduce the results in:

> Yating Zou, Jeffrey Näf (2026). *A missing guarantee for MICE: population-level convergence with nonparametric conditionals*. arXiv:2612.49031.

## Overview

The multiple imputation by chained equations (MICE) methodology, supplied with nonparametric conditionals, is one of the most widely used approaches to handle missing values in real-data analysis. 
Despite its empirical success, two fundamental questions remain open: when is nonparametric MICE guaranteed to converge, and what does it converge to?
In this paper, we formalize MICE as the iteration of a self-map on the set of complete-data distributions compatible with the observed data. We then show that MICE, although not derived from any likelihood, implicitly targets the same ignoring maximum likelihood problem as the EM algorithm. 
This allows us to establish, at the population level, that (1) MICE converges under mild regularity conditions on the imputed conditionals; (2) it converges to the (unique) MAR representation of the observed-data distribution; and (3) if, additionally, the missingness is MAR-like, a class that includes general MAR and certain MNAR mechanisms, the limit recovers the true complete-data density.

This code reproduces the experiments in the paper. In particular the "Jupyter Files" folder contains all the files needed to run the code. We note that we added an optimized version of the code in
https://github.com/huimin-hu-stat/MAR-v2 to have access to the "ignoring GMM" as well as some helper functions. 

## Citation

```bibtex
@article{MICEconvergence,
  title   = {A missing guarantee for MICE: population-level convergence with nonparametric conditionals},
  author  = {Yating Zou, Jeffrey Näf},
  journal = {arXiv:2612.49031},
  year    = {2026}
}
```

