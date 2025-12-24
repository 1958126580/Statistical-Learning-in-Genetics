# StatisticalLearningGenetics.jl

A comprehensive Julia implementation of statistical methods for genetics, based on
"Statistical Learning in Genetics: An Introduction Using R (Second Edition)"
by Daniel Sorensen and Daniel Gianola.

## Overview

StatisticalLearningGenetics.jl provides production-ready implementations of fundamental
and advanced statistical methods for quantitative genetics and genomic selection. The
package faithfully translates the methods and examples from Sorensen's textbook into
efficient, well-documented Julia code.

## Features

### Core Statistical Methods
- **Linear Models**: OLS, WLS, GLS, Ridge, LASSO, Elastic Net
- **Mixed Models**: Linear mixed models, BLUP, Henderson's equations
- **Bayesian Inference**: Conjugate analysis, Gibbs sampling, Metropolis-Hastings

### Quantitative Genetics
- **Relationship Matrices**: Numerator (A), Genomic (G), Combined (H)
- **Heritability**: Various estimation methods including REML and Bayesian
- **Breeding Values**: EBV, GEBV, accuracy computation

### Variance Component Estimation
- **ANOVA**: One-way, two-way, nested designs, sire model
- **REML**: EM algorithm, AI-REML for mixed models
- **Bayesian**: Gibbs sampling with proper priors

### Genomic Selection
- **GBLUP/RR-BLUP**: Genomic prediction using relationship matrices
- **Bayesian Alphabet**: BayesA, BayesB, BayesC, BayesCπ, BayesLasso
- **Cross-Validation**: K-fold, LOOCV, forward chaining

### MCMC Methods
- **Gibbs Sampling**: Full conditional samplers for various models
- **Metropolis-Hastings**: Random walk, independent, adaptive variants
- **Diagnostics**: ESS, Gelman-Rubin, Geweke, trace plots

## Quick Start

```julia
using StatisticalLearningGenetics

# Simulate genomic data
data = simulate_genomic_prediction_data(500, 100, 10000; h²=0.4)

# Fit GBLUP
result = fit(GBLUP, data.y_train, data.M_train)

# Cross-validate
cv = kfold_cv(GBLUP, data.y_train, data.M_train; k=5)
println("Prediction accuracy: ", cv.correlation)

# Fit BayesA
bayes_result = fit(BayesA, data.y_train, data.M_train; niter=10000)
```

## Installation

```julia
using Pkg
Pkg.add("StatisticalLearningGenetics")
```

## Citation

If you use this package in your research, please cite:

```bibtex
@software{statisticallearninggenetics,
  title = {StatisticalLearningGenetics.jl},
  author = {StatisticalLearningGenetics Development Team},
  year = {2024},
  note = {Based on "Statistical Learning in Genetics" by Daniel Sorensen}
}
```

## References

- Sorensen, D. (2019). Statistical Learning in Genetics: An Introduction Using R (Second Edition). Springer.
- Sorensen, D., & Gianola, D. (2002). Likelihood, Bayesian, and MCMC Methods in Quantitative Genetics. Springer.
- Henderson, C.R. (1984). Applications of Linear Models in Animal Breeding. University of Guelph.

## License

MIT License

