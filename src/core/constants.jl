# =============================================================================
# constants.jl - Mathematical and computational constants
# =============================================================================
#
# This module defines fundamental constants used throughout the package.
# Based on Chapter 2 of "Statistical Learning in Genetics" which establishes
# the mathematical foundations for probability and statistical inference.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 2
# =============================================================================

"""
Mathematical and computational constants for statistical genetics calculations.

These constants provide standardized values for numerical computations,
ensuring consistency and numerical stability across all package functions.
"""

# =============================================================================
# Mathematical Constants
# =============================================================================

"""
    LOG2PI

Natural logarithm of 2π, used in multivariate normal density calculations.
Pre-computed for efficiency as log(2π) ≈ 1.8378770664093453.
"""
const LOG2PI = log(2π)

"""
    LOGPI

Natural logarithm of π, used in various distribution calculations.
"""
const LOGPI = log(π)

"""
    SQRT2

Square root of 2, used in standard normal transformations.
"""
const SQRT2 = sqrt(2.0)

"""
    SQRT2PI

Square root of 2π, the normalizing constant for the standard normal distribution.
"""
const SQRT2PI = sqrt(2π)

"""
    INV_SQRT2PI

Inverse of √(2π), frequently used in normal density calculations.
This is the normalizing constant for the standard normal PDF: f(x) = (1/√2π)exp(-x²/2).
"""
const INV_SQRT2PI = 1.0 / SQRT2PI

"""
    LOG_INV_SQRT2PI

Natural log of 1/√(2π), used in log-likelihood calculations.
"""
const LOG_INV_SQRT2PI = -0.5 * LOG2PI

# =============================================================================
# Numerical Tolerance Constants
# =============================================================================

"""
    DEFAULT_TOL

Default numerical tolerance for convergence checks and equality comparisons.
Set to √ε where ε is machine epsilon for Float64.

This tolerance is appropriate for most iterative algorithms where we expect
convergence to a solution with some numerical precision.
"""
const DEFAULT_TOL = sqrt(eps(Float64))

"""
    STRICT_TOL

Stricter numerical tolerance for high-precision calculations.
Set to ε^(2/3) where ε is machine epsilon for Float64.
"""
const STRICT_TOL = eps(Float64)^(2/3)

"""
    RELAXED_TOL

More relaxed tolerance for approximate comparisons.
Set to ε^(1/3) where ε is machine epsilon for Float64.
"""
const RELAXED_TOL = eps(Float64)^(1/3)

"""
    CHOLESKY_TOL

Tolerance for Cholesky decomposition numerical stability checks.
When adding diagonal elements to ensure positive definiteness,
this tolerance determines the minimum eigenvalue threshold.
"""
const CHOLESKY_TOL = 1e-10

"""
    SINGULARITY_TOL

Tolerance for detecting singular or near-singular matrices.
Used in matrix inversion and solving linear systems.
"""
const SINGULARITY_TOL = 1e-12

# =============================================================================
# Algorithm Constants
# =============================================================================

"""
    DEFAULT_MAXITER

Default maximum number of iterations for iterative algorithms.
Applies to REML estimation, MCMC samplers, and optimization routines.
"""
const DEFAULT_MAXITER = 10000

"""
    DEFAULT_BURNIN

Default burn-in period for MCMC samplers (number of initial samples to discard).
Following standard practice of discarding 10-20% of total iterations.
"""
const DEFAULT_BURNIN = 1000

"""
    DEFAULT_THIN

Default thinning interval for MCMC chains.
Store every nth sample to reduce autocorrelation in stored chains.
"""
const DEFAULT_THIN = 10

"""
    DEFAULT_MCMC_ITER

Default number of MCMC iterations for Bayesian estimation.
This provides a balance between computational cost and posterior estimation accuracy.
"""
const DEFAULT_MCMC_ITER = 50000

"""
    DEFAULT_NCHAINS

Default number of MCMC chains for convergence diagnostics.
Multiple chains enable Gelman-Rubin convergence diagnostics.
"""
const DEFAULT_NCHAINS = 4

# =============================================================================
# Genomic Constants
# =============================================================================

"""
    DEFAULT_MAF_THRESHOLD

Default minor allele frequency (MAF) threshold for quality control.
SNPs with MAF below this threshold are typically excluded from analysis.

Following standard practice in genomic studies (Marees et al., 2018),
MAF < 0.01 filters out rare variants that may be genotyping errors.
"""
const DEFAULT_MAF_THRESHOLD = 0.01

"""
    DEFAULT_HWE_PVALUE

Default p-value threshold for Hardy-Weinberg Equilibrium (HWE) test.
SNPs deviating significantly from HWE may indicate genotyping errors.
"""
const DEFAULT_HWE_PVALUE = 1e-6

"""
    DEFAULT_MISSING_THRESHOLD

Default threshold for individual and SNP missingness.
Samples or SNPs with missing rates above this are typically excluded.
"""
const DEFAULT_MISSING_THRESHOLD = 0.05

# =============================================================================
# Prior Distribution Defaults
# =============================================================================

"""
    DEFAULT_PRIOR_VAR

Default prior variance for normal priors on regression coefficients.
A large value (1000) represents a weakly informative prior.

From Sorensen & Gianola (2002), Chapter 3: "Diffuse priors are appropriate
when prior knowledge is limited, allowing the data to dominate inference."
"""
const DEFAULT_PRIOR_VAR = 1000.0

"""
    DEFAULT_PRIOR_DF

Default degrees of freedom for inverse chi-squared priors on variance components.
A small value (4) provides a weakly informative prior with finite variance.

The prior variance of σ² ~ Inv-χ²(ν, S) is 2S²/((ν-2)²(ν-4)) for ν > 4.
Using ν = 4 gives an improper prior, so ν = 4.001 is sometimes used instead.
"""
const DEFAULT_PRIOR_DF = 4.0

"""
    DEFAULT_PRIOR_SCALE

Default scale parameter for inverse chi-squared priors.
Combined with DEFAULT_PRIOR_DF, this centers the prior on reasonable variance values.
"""
const DEFAULT_PRIOR_SCALE = 1.0

# =============================================================================
# Cross-Validation Defaults
# =============================================================================

"""
    DEFAULT_NFOLDS

Default number of folds for k-fold cross-validation.
10-fold CV is a standard choice balancing bias-variance tradeoff.
"""
const DEFAULT_NFOLDS = 10

"""
    DEFAULT_NREPS

Default number of repetitions for repeated cross-validation.
Multiple repetitions reduce variance of CV estimates.
"""
const DEFAULT_NREPS = 1

# =============================================================================
# Display Constants
# =============================================================================

"""
    DEFAULT_DIGITS

Default number of significant digits for displaying results.
"""
const DEFAULT_DIGITS = 6

"""
    MAX_PRINT_ELEMENTS

Maximum number of elements to print when displaying large arrays or matrices.
"""
const MAX_PRINT_ELEMENTS = 10

# =============================================================================
# Genetic Constants
# =============================================================================

"""
    MENDELIAN_SAMPLING_FACTOR

Factor for Mendelian sampling variance in pedigree-based analyses.
For an individual with parents p and q: Var(a_i|a_p, a_q) = 0.5 * (1 - 0.5*(F_p + F_q)) * σ²_a

When parents are non-inbred (F_p = F_q = 0), this simplifies to 0.5 * σ²_a.
"""
const MENDELIAN_SAMPLING_FACTOR = 0.5

"""
    ADDITIVE_GENETIC_COEFFICIENT

Coefficient for additive genetic relationships in diploid organisms.
An individual receives half of its alleles from each parent,
leading to a coefficient of 0.5 for parent-offspring relationships.
"""
const ADDITIVE_GENETIC_COEFFICIENT = 0.5
