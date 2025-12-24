"""
    StatisticalLearningGenetics

A comprehensive Julia implementation of statistical methods for genetics, based on
"Statistical Learning in Genetics: An Introduction Using R (Second Edition)"
by Daniel Sorensen and Daniel Gianola.

This package provides production-ready implementations of:
- Probability and statistical foundations
- Bayesian inference methods
- Linear regression models
- Mixed linear models and BLUP
- Quantitative genetics theory
- Variance component estimation (REML, ANOVA, Bayesian)
- Genomic selection (GBLUP, BayesA, BayesB, BayesC, BayesCπ, BayesLasso)
- MCMC methods (Gibbs sampling, Metropolis-Hastings)

# Quick Start

```julia
using StatisticalLearningGenetics

# Create a simple linear model
X = randn(100, 5)
β = [1.0, 2.0, -1.0, 0.5, 1.5]
y = X * β + 0.5 * randn(100)

# Fit using OLS
model = fit(LinearModel, X, y)

# Bayesian estimation via Gibbs sampling
posterior = gibbs_linear_regression(y, X, niter=10000)

# Genomic selection with BayesA
gmodel = fit(BayesA, y, X, niter=50000)
```

# Module Organization

- `Core`: Probability distributions, matrix utilities, and common functions
- `Bayesian`: Bayesian inference framework and posterior computation
- `LinearModels`: Ordinary and generalized linear models
- `MixedModels`: Linear mixed models and BLUP
- `QuantitativeGenetics`: Genetic theory, relationship matrices, heritability
- `VarianceComponents`: REML, ANOVA, and Bayesian variance estimation
- `GenomicSelection`: Modern genomic prediction methods
- `MCMC`: Markov Chain Monte Carlo algorithms

# References

Sorensen, D., & Gianola, D. (2002). Likelihood, Bayesian, and MCMC Methods
in Quantitative Genetics. Springer.

Sorensen, D. (2019). Statistical Learning in Genetics: An Introduction Using R
(Second Edition). Springer.
"""
module StatisticalLearningGenetics

# =============================================================================
# Standard Library Imports
# =============================================================================
using LinearAlgebra
using SparseArrays
using Statistics
using Random
using Printf
using Logging

# =============================================================================
# External Package Imports
# =============================================================================
using Distributions
using StatsBase
using StatsFuns
using SpecialFunctions
using PDMats
using ForwardDiff
using Optim
using ProgressMeter

# =============================================================================
# Core Submodules
# =============================================================================
include("core/constants.jl")
include("core/types.jl")
include("core/matrix_utils.jl")
include("core/probability.jl")
include("core/validation.jl")

# =============================================================================
# Statistical Modules
# =============================================================================
include("bayesian/priors.jl")
include("bayesian/posteriors.jl")
include("bayesian/inference.jl")

include("linear_models/ols.jl")
include("linear_models/gls.jl")
include("linear_models/ridge.jl")
include("linear_models/lasso.jl")

include("mixed_models/lmm.jl")
include("mixed_models/blup.jl")
include("mixed_models/henderson.jl")

include("quantitative_genetics/relationship.jl")
include("quantitative_genetics/heritability.jl")
include("quantitative_genetics/breeding_value.jl")
include("quantitative_genetics/genetic_variance.jl")

include("variance_components/anova.jl")
include("variance_components/reml.jl")
include("variance_components/bayesian_vc.jl")

include("genomic_selection/gblup.jl")
include("genomic_selection/bayesian_alphabet.jl")
include("genomic_selection/cross_validation.jl")

include("mcmc/gibbs.jl")
include("mcmc/metropolis_hastings.jl")
include("mcmc/diagnostics.jl")

include("utils/io.jl")
include("utils/plotting.jl")
include("utils/simulation.jl")

# =============================================================================
# Exports - Core Types
# =============================================================================
export
    # Abstract types
    AbstractModel,
    AbstractPrior,
    AbstractPosterior,
    AbstractMCMCResult,

    # Model types
    LinearModel,
    LinearMixedModel,
    GeneticModel,
    GenomicModel,

    # Result types
    ModelFit,
    MCMCChain,
    VarianceComponentResult,
    GenomicPredictionResult

# =============================================================================
# Exports - Core Functions
# =============================================================================
export
    # Model fitting
    fit,
    predict,
    residuals,
    coef,
    vcov,
    loglikelihood,
    aic,
    bic,

    # Matrix utilities
    make_positive_definite,
    is_positive_definite,
    safe_cholesky,
    kronecker,
    vec_to_matrix,
    matrix_to_vec,

    # Probability utilities
    dnorm,
    pnorm,
    qnorm,
    dmvnorm,
    rwishart,
    rinvwishart,
    dinvchisq,
    rinvchisq,
    dscaled_inv_chisq,
    rscaled_inv_chisq

# =============================================================================
# Exports - Bayesian Inference
# =============================================================================
export
    # Prior distributions
    NormalPrior,
    GammaPrior,
    InverseGammaPrior,
    InverseChiSquaredPrior,
    ScaledInverseChiSquaredPrior,
    UniformPrior,
    FlatPrior,
    NormalGammaPrior,
    NormalInverseWishartPrior,

    # Posterior computation
    posterior_mean,
    posterior_mode,
    posterior_variance,
    posterior_interval,
    hpd_interval,

    # Bayesian analysis
    marginal_likelihood,
    bayes_factor,
    dic

# =============================================================================
# Exports - Linear Models
# =============================================================================
export
    # OLS and variants
    OrdinaryLeastSquares,
    WeightedLeastSquares,
    GeneralizedLeastSquares,

    # Regularized regression
    RidgeRegression,
    LassoRegression,
    ElasticNet,

    # Model diagnostics
    r_squared,
    adjusted_r_squared,
    residual_standard_error,
    leverage,
    cooks_distance,
    studentized_residuals

# =============================================================================
# Exports - Mixed Models
# =============================================================================
export
    # Mixed model fitting
    LinearMixedModel,
    fit_lmm,

    # BLUP
    blup,
    blue,

    # Henderson's equations
    henderson_mme,
    solve_mme,

    # Variance components
    var_a,
    var_e,
    var_ratio

# =============================================================================
# Exports - Quantitative Genetics
# =============================================================================
export
    # Relationship matrices
    numerator_relationship_matrix,
    genomic_relationship_matrix,
    combined_relationship_matrix,
    inverse_relationship_matrix,

    # Heritability
    heritability,
    repeatability,
    genetic_correlation,
    phenotypic_correlation,

    # Breeding values
    breeding_value,
    estimated_breeding_value,
    accuracy_ebv,

    # Genetic parameters
    additive_variance,
    dominance_variance,
    epistatic_variance,
    environmental_variance

# =============================================================================
# Exports - Variance Component Estimation
# =============================================================================
export
    # ANOVA methods
    anova_variance_components,
    type1_ss,
    type3_ss,

    # REML
    reml,
    reml_variance_components,

    # Bayesian estimation
    gibbs_variance_components,
    bayesian_variance_components

# =============================================================================
# Exports - Genomic Selection
# =============================================================================
export
    # GBLUP
    GBLUP,
    snp_blup,
    rrblup,

    # Bayesian alphabet
    BayesA,
    BayesB,
    BayesC,
    BayesCpi,
    BayesLasso,
    BayesR,

    # Cross-validation
    cross_validate,
    kfold_cv,
    leave_one_out_cv,

    # Prediction accuracy
    prediction_accuracy,
    gebv

# =============================================================================
# Exports - MCMC Methods
# =============================================================================
export
    # Gibbs sampling
    gibbs_sampler,
    gibbs_linear_regression,
    gibbs_mixed_model,

    # Metropolis-Hastings
    metropolis_hastings,
    random_walk_mh,
    independent_mh,
    adaptive_mh,

    # Diagnostics
    effective_sample_size,
    gelman_rubin,
    geweke_test,
    heidelberger_welch,
    autocorrelation,
    trace_plot,
    density_plot,
    chain_summary

# =============================================================================
# Exports - Utilities
# =============================================================================
export
    # Data I/O
    read_pedigree,
    write_pedigree,
    read_genotypes,
    write_genotypes,
    read_phenotypes,

    # Simulation
    simulate_pedigree,
    simulate_phenotypes,
    simulate_genotypes,
    simulate_qtl,

    # Plotting
    manhattan_plot,
    qq_plot,
    pca_plot

# =============================================================================
# Package Initialization
# =============================================================================
function __init__()
    @info "StatisticalLearningGenetics v1.0.0 loaded successfully"
    @info "Based on 'Statistical Learning in Genetics' by Daniel Sorensen"
end

end # module StatisticalLearningGenetics
