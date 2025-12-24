# =============================================================================
# probability.jl - Probability distributions and sampling utilities
# =============================================================================
#
# This module provides probability distribution functions and random sampling
# utilities essential for Bayesian inference in statistical genetics.
#
# Key distributions for genetics applications:
# - Normal/Gaussian: Breeding values, polygenic effects
# - Inverse Chi-squared: Variance component priors
# - Wishart/Inverse Wishart: Covariance matrix priors
# - Multivariate Normal: Joint distributions of effects
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 3: Bayesian Inference
# =============================================================================

using Distributions
using LinearAlgebra
using Random
using SpecialFunctions
using StatsFuns

# =============================================================================
# Normal Distribution Utilities
# =============================================================================

"""
    dnorm(x::Real; μ::Real=0.0, σ::Real=1.0, log::Bool=false) -> Real

Probability density of the normal distribution at x.

The normal PDF is:
    f(x|μ,σ) = (1/√(2πσ²)) exp(-(x-μ)²/(2σ²))

# Arguments
- `x`: Point at which to evaluate density
- `μ`: Mean (default: 0)
- `σ`: Standard deviation (default: 1)
- `log`: Return log-density if true (default: false)

# Returns
Probability density (or log-density if `log=true`)

# Example
```julia
dnorm(0.0)  # ≈ 0.3989 (standard normal at 0)
dnorm(1.0, μ=0.0, σ=2.0, log=true)  # log-density
```

# Reference
Sorensen & Gianola (2019), Chapter 2
"""
function dnorm(x::Real; μ::Real=0.0, σ::Real=1.0, log::Bool=false)
    σ > 0 || throw(DomainError(σ, "Standard deviation must be positive"))

    z = (x - μ) / σ

    if log
        return -0.5 * LOG2PI - Base.log(σ) - 0.5 * z^2
    else
        return exp(-0.5 * z^2) / (SQRT2PI * σ)
    end
end

"""
    pnorm(x::Real; μ::Real=0.0, σ::Real=1.0, lower_tail::Bool=true,
          log_p::Bool=false) -> Real

Cumulative distribution function of the normal distribution.

# Arguments
- `x`: Quantile
- `μ`: Mean (default: 0)
- `σ`: Standard deviation (default: 1)
- `lower_tail`: If true, return P(X ≤ x), else P(X > x) (default: true)
- `log_p`: Return log(probability) if true (default: false)

# Returns
Probability P(X ≤ x) or P(X > x)

# Example
```julia
pnorm(0.0)  # 0.5 (median of standard normal)
pnorm(1.96)  # ≈ 0.975 (97.5th percentile)
```
"""
function pnorm(x::Real; μ::Real=0.0, σ::Real=1.0, lower_tail::Bool=true,
               log_p::Bool=false)
    σ > 0 || throw(DomainError(σ, "Standard deviation must be positive"))

    z = (x - μ) / σ
    p = normcdf(z)

    if !lower_tail
        p = 1 - p
    end

    if log_p
        return Base.log(p)
    else
        return p
    end
end

"""
    qnorm(p::Real; μ::Real=0.0, σ::Real=1.0, lower_tail::Bool=true,
          log_p::Bool=false) -> Real

Quantile function (inverse CDF) of the normal distribution.

# Arguments
- `p`: Probability (or log-probability if log_p=true)
- `μ`: Mean (default: 0)
- `σ`: Standard deviation (default: 1)
- `lower_tail`: If true, find x s.t. P(X ≤ x) = p (default: true)
- `log_p`: p is given as log(probability) if true (default: false)

# Returns
Quantile x such that P(X ≤ x) = p

# Example
```julia
qnorm(0.975)  # ≈ 1.96 (for 95% two-sided CI)
qnorm(0.5)    # 0.0 (median)
```
"""
function qnorm(p::Real; μ::Real=0.0, σ::Real=1.0, lower_tail::Bool=true,
               log_p::Bool=false)
    σ > 0 || throw(DomainError(σ, "Standard deviation must be positive"))

    if log_p
        p = exp(p)
    end

    if !lower_tail
        p = 1 - p
    end

    0 ≤ p ≤ 1 || throw(DomainError(p, "Probability must be in [0,1]"))

    return μ + σ * norminvcdf(p)
end

"""
    rnorm(n::Int=1; μ::Real=0.0, σ::Real=1.0, rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Generate random samples from a normal distribution.

# Arguments
- `n`: Number of samples (default: 1)
- `μ`: Mean (default: 0)
- `σ`: Standard deviation (default: 1)
- `rng`: Random number generator (default: global RNG)

# Returns
Vector of n random samples

# Example
```julia
samples = rnorm(1000, μ=5.0, σ=2.0)
mean(samples)  # ≈ 5.0
std(samples)   # ≈ 2.0
```
"""
function rnorm(n::Int=1; μ::Real=0.0, σ::Real=1.0,
               rng::AbstractRNG=Random.GLOBAL_RNG)
    σ > 0 || throw(DomainError(σ, "Standard deviation must be positive"))
    n > 0 || throw(DomainError(n, "Number of samples must be positive"))

    return μ .+ σ .* randn(rng, n)
end

# =============================================================================
# Multivariate Normal Distribution
# =============================================================================

"""
    dmvnorm(x::AbstractVector, μ::AbstractVector, Σ::AbstractMatrix;
            log::Bool=false) -> Real

Multivariate normal density at point x.

The multivariate normal PDF is:
    f(x|μ,Σ) = (2π)^(-k/2) |Σ|^(-1/2) exp(-½(x-μ)'Σ⁻¹(x-μ))

# Arguments
- `x`: Point at which to evaluate (k-vector)
- `μ`: Mean vector (k-vector)
- `Σ`: Covariance matrix (k×k positive definite)
- `log`: Return log-density if true (default: false)

# Returns
Density (or log-density)

# Example
```julia
μ = [0.0, 0.0]
Σ = [1.0 0.5; 0.5 1.0]
x = [0.5, 0.5]
dmvnorm(x, μ, Σ)  # ≈ 0.127
```

# Reference
Sorensen & Gianola (2002), Chapter 3
"""
function dmvnorm(x::AbstractVector{T}, μ::AbstractVector{T},
                 Σ::AbstractMatrix{T}; log::Bool=false) where T<:Real
    k = length(x)
    length(μ) == k || throw(DimensionMismatch("x and μ must have same length"))
    size(Σ) == (k, k) || throw(DimensionMismatch("Σ must be k×k"))

    # Use Cholesky for numerical stability
    chol = safe_cholesky(Symmetric(Σ))
    L = chol.L

    # Compute (x-μ)'Σ⁻¹(x-μ) = ||L⁻¹(x-μ)||²
    diff = x - μ
    z = L \ diff
    quad_form = dot(z, z)

    # Log determinant from Cholesky: log|Σ| = 2*sum(log(diag(L)))
    log_det = 2 * sum(Base.log.(diag(L)))

    log_dens = -0.5 * (k * LOG2PI + log_det + quad_form)

    if log
        return log_dens
    else
        return exp(log_dens)
    end
end

"""
    rmvnorm(n::Int, μ::AbstractVector, Σ::AbstractMatrix;
            rng::AbstractRNG=Random.GLOBAL_RNG) -> Matrix

Generate random samples from a multivariate normal distribution.

# Arguments
- `n`: Number of samples
- `μ`: Mean vector (k-vector)
- `Σ`: Covariance matrix (k×k)
- `rng`: Random number generator

# Returns
n×k matrix where each row is a sample

# Method
Uses the Cholesky decomposition: if Z ~ N(0, I) then μ + LZ ~ N(μ, Σ)
where Σ = LL'.

# Example
```julia
μ = [1.0, 2.0]
Σ = [1.0 0.5; 0.5 2.0]
samples = rmvnorm(1000, μ, Σ)
mean(samples, dims=1)  # ≈ [1.0, 2.0]
cov(samples)           # ≈ Σ
```
"""
function rmvnorm(n::Int, μ::AbstractVector{T}, Σ::AbstractMatrix{T};
                 rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real
    k = length(μ)
    size(Σ) == (k, k) || throw(DimensionMismatch("Σ must be k×k"))

    chol = safe_cholesky(Symmetric(Σ))
    L = chol.L

    # Generate standard normals and transform
    Z = randn(rng, n, k)
    samples = Z * L' .+ μ'

    return samples
end

"""
    rmvnorm_chol(n::Int, μ::AbstractVector, L::LowerTriangular;
                 rng::AbstractRNG=Random.GLOBAL_RNG) -> Matrix

Generate multivariate normal samples using a pre-computed Cholesky factor.

More efficient when generating multiple sets of samples from the same
distribution, as the Cholesky decomposition only needs to be computed once.

# Arguments
- `n`: Number of samples
- `μ`: Mean vector
- `L`: Lower triangular Cholesky factor (Σ = LL')
- `rng`: Random number generator

# Returns
n×k matrix of samples
"""
function rmvnorm_chol(n::Int, μ::AbstractVector{T}, L::LowerTriangular{T};
                      rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real
    k = length(μ)
    Z = randn(rng, n, k)
    return Z * L' .+ μ'
end

# =============================================================================
# Inverse Chi-Squared and Scaled Inverse Chi-Squared Distributions
# =============================================================================

"""
    dinvchisq(x::Real, ν::Real; log::Bool=false) -> Real

Density of the inverse chi-squared distribution at x.

If X ~ χ²(ν), then 1/X ~ Inv-χ²(ν).

The PDF is:
    f(x|ν) = (2^(-ν/2)/Γ(ν/2)) x^(-ν/2-1) exp(-1/(2x))

# Arguments
- `x`: Point at which to evaluate (must be positive)
- `ν`: Degrees of freedom
- `log`: Return log-density if true

# Returns
Density or log-density

# Reference
Sorensen & Gianola (2002), Section 3.4
"""
function dinvchisq(x::Real, ν::Real; log::Bool=false)
    x > 0 || throw(DomainError(x, "x must be positive"))
    ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))

    # Using InverseGamma relationship: Inv-χ²(ν) = InverseGamma(ν/2, 1/2)
    α = ν / 2
    β = 0.5

    log_dens = α * Base.log(β) - loggamma(α) - (α + 1) * Base.log(x) - β / x

    if log
        return log_dens
    else
        return exp(log_dens)
    end
end

"""
    rinvchisq(n::Int, ν::Real; rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Generate samples from the inverse chi-squared distribution.

# Arguments
- `n`: Number of samples
- `ν`: Degrees of freedom
- `rng`: Random number generator

# Returns
Vector of n samples

# Method
If X ~ χ²(ν), then 1/X ~ Inv-χ²(ν).
We use the InverseGamma relationship.
"""
function rinvchisq(n::Int, ν::Real; rng::AbstractRNG=Random.GLOBAL_RNG)
    ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
    n > 0 || throw(DomainError(n, "n must be positive"))

    # Inv-χ²(ν) = InverseGamma(ν/2, 1/2)
    dist = InverseGamma(ν/2, 0.5)
    return rand(rng, dist, n)
end

"""
    dscaled_inv_chisq(x::Real, ν::Real, s²::Real; log::Bool=false) -> Real

Density of the scaled inverse chi-squared distribution.

If X ~ Inv-χ²(ν), then s²X ~ Scaled-Inv-χ²(ν, s²).

The PDF is:
    f(x|ν,s²) = ((νs²/2)^(ν/2) / Γ(ν/2)) x^(-ν/2-1) exp(-νs²/(2x))

This is the standard prior for variance parameters in Bayesian analysis.

# Arguments
- `x`: Point at which to evaluate (must be positive)
- `ν`: Degrees of freedom
- `s²`: Scale parameter (prior expectation for σ² when ν > 2)
- `log`: Return log-density if true

# Returns
Density or log-density

# Properties
- E[X] = νs²/(ν-2) for ν > 2
- Mode = νs²/(ν+2)
- As ν → ∞, the distribution concentrates at s²

# Reference
Sorensen & Gianola (2002), Section 3.4.2
Gelman et al. (2013), Bayesian Data Analysis
"""
function dscaled_inv_chisq(x::Real, ν::Real, s²::Real; log::Bool=false)
    x > 0 || throw(DomainError(x, "x must be positive"))
    ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
    s² > 0 || throw(DomainError(s², "Scale must be positive"))

    # Scaled-Inv-χ²(ν, s²) = InverseGamma(ν/2, νs²/2)
    α = ν / 2
    β = ν * s² / 2

    log_dens = α * Base.log(β) - loggamma(α) - (α + 1) * Base.log(x) - β / x

    if log
        return log_dens
    else
        return exp(log_dens)
    end
end

"""
    rscaled_inv_chisq(n::Int, ν::Real, s²::Real;
                       rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Generate samples from the scaled inverse chi-squared distribution.

# Arguments
- `n`: Number of samples
- `ν`: Degrees of freedom
- `s²`: Scale parameter
- `rng`: Random number generator

# Returns
Vector of n samples

# Example
```julia
# Prior for variance with ν=4, s²=1.0
# E[σ²] = 4*1/(4-2) = 2.0
samples = rscaled_inv_chisq(10000, 4.0, 1.0)
mean(samples)  # ≈ 2.0
```
"""
function rscaled_inv_chisq(n::Int, ν::Real, s²::Real;
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
    s² > 0 || throw(DomainError(s², "Scale must be positive"))
    n > 0 || throw(DomainError(n, "n must be positive"))

    # Scaled-Inv-χ²(ν, s²) = InverseGamma(ν/2, νs²/2)
    dist = InverseGamma(ν/2, ν*s²/2)
    return rand(rng, dist, n)
end

# =============================================================================
# Wishart and Inverse Wishart Distributions
# =============================================================================

"""
    rwishart(ν::Real, Σ::AbstractMatrix;
             rng::AbstractRNG=Random.GLOBAL_RNG) -> Matrix

Generate a random matrix from the Wishart distribution W(ν, Σ).

If X₁,...,Xₙ ~ N(0, Σ) independently, then ∑XᵢXᵢ' ~ W(n, Σ).

The Wishart distribution is the conjugate prior for the precision matrix
(inverse covariance) of a multivariate normal distribution.

# Arguments
- `ν`: Degrees of freedom (must be ≥ p for non-singular samples)
- `Σ`: Scale matrix (p × p positive definite)
- `rng`: Random number generator

# Returns
Random p × p positive definite matrix from W(ν, Σ)

# Method
Uses the Bartlett decomposition for efficient sampling.

# Example
```julia
Σ = [1.0 0.5; 0.5 1.0]
W = rwishart(10, Σ)  # W ~ W(10, Σ)
```

# Reference
Sorensen & Gianola (2002), Chapter 3
"""
function rwishart(ν::Real, Σ::AbstractMatrix{T};
                  rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real
    p = size(Σ, 1)
    size(Σ, 2) == p || throw(DimensionMismatch("Σ must be square"))
    ν ≥ p || throw(DomainError(ν, "Degrees of freedom must be ≥ dimension"))

    # Cholesky decomposition of scale matrix
    L = cholesky(Symmetric(Σ)).L

    # Bartlett decomposition: A = L * T where T is lower triangular
    # with T[i,i] ~ √χ²(ν-i+1) and T[i,j] ~ N(0,1) for i > j
    A = zeros(T, p, p)

    for i in 1:p
        A[i, i] = sqrt(rand(rng, Chisq(ν - i + 1)))
        for j in 1:(i-1)
            A[i, j] = randn(rng)
        end
    end

    # W = LAA'L'
    LA = L * A
    return LA * LA'
end

"""
    rinvwishart(ν::Real, Ψ::AbstractMatrix;
                rng::AbstractRNG=Random.GLOBAL_RNG) -> Matrix

Generate a random matrix from the inverse Wishart distribution IW(ν, Ψ).

If W ~ W(ν, Ψ⁻¹), then W⁻¹ ~ IW(ν, Ψ).

The inverse Wishart is the conjugate prior for the covariance matrix
of a multivariate normal distribution.

# Arguments
- `ν`: Degrees of freedom (must be > p + 1 for E[X] to exist)
- `Ψ`: Scale matrix (p × p positive definite)
- `rng`: Random number generator

# Returns
Random p × p positive definite matrix from IW(ν, Ψ)

# Properties
- E[X] = Ψ / (ν - p - 1) for ν > p + 1
- Mode = Ψ / (ν + p + 1)

# Example
```julia
Ψ = [1.0 0.5; 0.5 1.0]
Σ = rinvwishart(10, Ψ)  # Prior draw for covariance matrix
```

# Reference
Sorensen & Gianola (2002), Section 3.4
"""
function rinvwishart(ν::Real, Ψ::AbstractMatrix{T};
                     rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real
    p = size(Ψ, 1)
    size(Ψ, 2) == p || throw(DimensionMismatch("Ψ must be square"))
    ν > p - 1 || throw(DomainError(ν, "Degrees of freedom must be > p-1"))

    # IW(ν, Ψ) can be sampled by inverting W(ν, Ψ⁻¹)
    Ψ_inv = inv(Symmetric(Ψ))
    W = rwishart(ν, Ψ_inv, rng=rng)
    return inv(Symmetric(W))
end

"""
    dinvwishart(X::AbstractMatrix, ν::Real, Ψ::AbstractMatrix;
                log::Bool=false) -> Real

Density of the inverse Wishart distribution at matrix X.

# Arguments
- `X`: Point at which to evaluate (p × p positive definite)
- `ν`: Degrees of freedom
- `Ψ`: Scale matrix (p × p positive definite)
- `log`: Return log-density if true

# Returns
Density or log-density
"""
function dinvwishart(X::AbstractMatrix{T}, ν::Real, Ψ::AbstractMatrix{T};
                     log::Bool=false) where T<:Real
    p = size(X, 1)
    is_positive_definite(X) || throw(DomainError(X, "X must be positive definite"))
    is_positive_definite(Ψ) || throw(DomainError(Ψ, "Ψ must be positive definite"))

    # Log normalizing constant
    log_norm = (ν * p / 2) * Base.log(2) + logmvgamma(p, ν/2) -
               (ν / 2) * logdet(Ψ)

    # Log kernel
    log_kernel = -((ν + p + 1) / 2) * logdet(X) - 0.5 * tr(Ψ / X)

    log_dens = log_kernel - log_norm

    if log
        return log_dens
    else
        return exp(log_dens)
    end
end

"""
    logmvgamma(p::Int, a::Real) -> Real

Compute the log of the multivariate gamma function.

Γₚ(a) = π^(p(p-1)/4) ∏ᵢ₌₁ᵖ Γ(a + (1-i)/2)

Used in the normalizing constant of the Wishart distribution.
"""
function logmvgamma(p::Int, a::Real)
    a > (p - 1) / 2 || throw(DomainError(a, "a must be > (p-1)/2"))

    result = p * (p - 1) / 4 * LOGPI
    for i in 1:p
        result += loggamma(a + (1 - i) / 2)
    end

    return result
end

# =============================================================================
# Beta Distribution Utilities
# =============================================================================

"""
    dbeta(x::Real, α::Real, β::Real; log::Bool=false) -> Real

Density of the Beta distribution at x.

The Beta PDF is:
    f(x|α,β) = (Γ(α+β)/(Γ(α)Γ(β))) x^(α-1) (1-x)^(β-1)

# Arguments
- `x`: Point at which to evaluate (must be in [0,1])
- `α`: First shape parameter (must be positive)
- `β`: Second shape parameter (must be positive)
- `log`: Return log-density if true

# Returns
Density or log-density

# Application in Genetics
Used as prior for mixture proportions (e.g., π in BayesCπ).
"""
function dbeta(x::Real, α::Real, β::Real; log::Bool=false)
    0 ≤ x ≤ 1 || throw(DomainError(x, "x must be in [0,1]"))
    α > 0 || throw(DomainError(α, "α must be positive"))
    β > 0 || throw(DomainError(β, "β must be positive"))

    log_dens = (α - 1) * Base.log(x) + (β - 1) * Base.log(1 - x) +
               loggamma(α + β) - loggamma(α) - loggamma(β)

    if log
        return log_dens
    else
        return exp(log_dens)
    end
end

"""
    rbeta(n::Int, α::Real, β::Real; rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Generate samples from the Beta distribution.
"""
function rbeta(n::Int, α::Real, β::Real; rng::AbstractRNG=Random.GLOBAL_RNG)
    dist = Beta(α, β)
    return rand(rng, dist, n)
end

# =============================================================================
# Truncated Normal Distribution
# =============================================================================

"""
    rtruncnorm(n::Int, μ::Real, σ::Real, lower::Real, upper::Real;
               rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Generate samples from a truncated normal distribution.

The truncated normal is a normal distribution restricted to [lower, upper].

# Arguments
- `n`: Number of samples
- `μ`: Mean of the underlying normal
- `σ`: Standard deviation
- `lower`: Lower bound (can be -Inf)
- `upper`: Upper bound (can be Inf)
- `rng`: Random number generator

# Returns
Vector of n samples in [lower, upper]

# Method
Uses inverse CDF method for moderate truncation and rejection sampling
for extreme truncation.

# Application
Used for sampling constrained parameters (e.g., variances must be positive).
"""
function rtruncnorm(n::Int, μ::Real, σ::Real, lower::Real, upper::Real;
                    rng::AbstractRNG=Random.GLOBAL_RNG)
    lower < upper || throw(ArgumentError("lower must be less than upper"))
    σ > 0 || throw(DomainError(σ, "σ must be positive"))

    dist = TruncatedNormal(μ, σ, lower, upper)
    return rand(rng, dist, n)
end

"""
    rtruncnorm_positive(n::Int, μ::Real, σ::Real;
                        rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Generate samples from a normal distribution truncated to positive values.

Convenience function for sampling variance parameters.
"""
function rtruncnorm_positive(n::Int, μ::Real, σ::Real;
                             rng::AbstractRNG=Random.GLOBAL_RNG)
    return rtruncnorm(n, μ, σ, 0.0, Inf, rng=rng)
end

# =============================================================================
# Dirichlet Distribution
# =============================================================================

"""
    rdirichlet(n::Int, α::AbstractVector;
               rng::AbstractRNG=Random.GLOBAL_RNG) -> Matrix

Generate samples from the Dirichlet distribution.

The Dirichlet distribution is a multivariate generalization of the Beta
distribution, commonly used as a prior for categorical distributions.

# Arguments
- `n`: Number of samples
- `α`: Concentration parameter vector (all positive)
- `rng`: Random number generator

# Returns
n × k matrix where each row is a sample summing to 1

# Application
Prior for mixture proportions in multi-class models (e.g., BayesR).
"""
function rdirichlet(n::Int, α::AbstractVector{T};
                    rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real
    k = length(α)
    all(α .> 0) || throw(DomainError(α, "All α must be positive"))

    dist = Dirichlet(α)
    samples = Matrix{Float64}(undef, n, k)

    for i in 1:n
        samples[i, :] = rand(rng, dist)
    end

    return samples
end

# =============================================================================
# Sampling from Full Conditionals
# =============================================================================

"""
    sample_normal_full_conditional(y::AbstractVector, X::AbstractMatrix,
                                   σ²::Real, prior_mean::AbstractVector,
                                   prior_var::AbstractMatrix;
                                   rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector

Sample regression coefficients from their full conditional distribution.

Given the model y = Xβ + ε with ε ~ N(0, σ²I) and prior β ~ N(μ₀, Σ₀),
the full conditional is:
    β | y, σ² ~ N(μ_n, Σ_n)
where:
    Σ_n = (X'X/σ² + Σ₀⁻¹)⁻¹
    μ_n = Σ_n(X'y/σ² + Σ₀⁻¹μ₀)

# Arguments
- `y`: Response vector (n × 1)
- `X`: Design matrix (n × p)
- `σ²`: Residual variance
- `prior_mean`: Prior mean μ₀ (p × 1)
- `prior_var`: Prior covariance Σ₀ (p × p)
- `rng`: Random number generator

# Returns
Sample from the full conditional distribution of β

# Reference
Sorensen & Gianola (2002), Section 4.3
"""
function sample_normal_full_conditional(
    y::AbstractVector{T},
    X::AbstractMatrix{T},
    σ²::T,
    prior_mean::AbstractVector{T},
    prior_var::AbstractMatrix{T};
    rng::AbstractRNG=Random.GLOBAL_RNG
) where T<:Real

    p = size(X, 2)
    length(prior_mean) == p || throw(DimensionMismatch("prior_mean length mismatch"))
    size(prior_var) == (p, p) || throw(DimensionMismatch("prior_var size mismatch"))

    # Posterior precision (inverse variance)
    prior_prec = inv(Symmetric(prior_var))
    post_prec = (X'X) / σ² + prior_prec

    # Posterior covariance
    post_var = inv(Symmetric(post_prec))

    # Posterior mean
    post_mean = post_var * ((X'y) / σ² + prior_prec * prior_mean)

    # Sample from multivariate normal
    chol = cholesky(Symmetric(post_var))
    z = randn(rng, p)

    return post_mean + chol.L * z
end

"""
    sample_variance_full_conditional(residuals::AbstractVector,
                                     prior_df::Real, prior_scale::Real;
                                     rng::AbstractRNG=Random.GLOBAL_RNG) -> Real

Sample residual variance from its full conditional distribution.

Given residuals e = y - Xβ and prior σ² ~ Scaled-Inv-χ²(ν₀, S₀),
the full conditional is:
    σ² | e ~ Scaled-Inv-χ²(ν_n, S_n)
where:
    ν_n = ν₀ + n
    ν_n S_n = ν₀S₀ + e'e

# Arguments
- `residuals`: Model residuals (n × 1)
- `prior_df`: Prior degrees of freedom ν₀
- `prior_scale`: Prior scale S₀
- `rng`: Random number generator

# Returns
Sample from the full conditional distribution of σ²

# Reference
Sorensen & Gianola (2002), Section 4.3
"""
function sample_variance_full_conditional(
    residuals::AbstractVector{T},
    prior_df::Real,
    prior_scale::Real;
    rng::AbstractRNG=Random.GLOBAL_RNG
) where T<:Real

    n = length(residuals)
    ss = sum(residuals.^2)

    # Posterior parameters
    post_df = prior_df + n
    post_scale = (prior_df * prior_scale + ss) / post_df

    # Sample from scaled inverse chi-squared
    return rscaled_inv_chisq(1, post_df, post_scale, rng=rng)[1]
end
