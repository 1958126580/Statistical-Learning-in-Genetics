# =============================================================================
# priors.jl - Prior distribution specifications for Bayesian inference
# =============================================================================
#
# This module defines prior distribution types used in Bayesian statistical
# genetics analyses. Prior selection is critical in Bayesian inference,
# especially with limited data where priors substantially influence posteriors.
#
# Key concepts from Sorensen & Gianola (2019), Chapter 3:
# - Conjugate priors: Lead to closed-form posteriors
# - Non-informative priors: Let data dominate inference
# - Informative priors: Incorporate prior knowledge
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 3
# =============================================================================

using Distributions
using LinearAlgebra

# =============================================================================
# Prior Type Definitions
# =============================================================================

"""
    NormalPrior <: AbstractPrior

Normal (Gaussian) prior distribution for location parameters.

    β ~ N(μ, σ²)

Conjugate prior for the mean of a normal distribution with known variance.

# Fields
- `μ::Float64`: Prior mean
- `σ²::Float64`: Prior variance

# Properties
- Conjugacy: With normal likelihood, posterior is also normal
- Shrinkage: Pulls estimates toward prior mean μ

# Example
```julia
prior = NormalPrior(0.0, 100.0)  # Centered at 0, fairly diffuse
```

# Reference
Sorensen & Gianola (2019), Section 3.2
"""
struct NormalPrior <: AbstractPrior
    μ::Float64
    σ²::Float64

    function NormalPrior(μ::Real, σ²::Real)
        σ² > 0 || throw(DomainError(σ², "Prior variance must be positive"))
        new(Float64(μ), Float64(σ²))
    end
end

# Default: standard normal prior
NormalPrior() = NormalPrior(0.0, 1.0)

# Convenience constructor with standard deviation
NormalPrior(; μ::Real=0.0, σ::Real=1.0) = NormalPrior(μ, σ^2)

"""
    logpdf(prior::NormalPrior, x::Real) -> Real

Log probability density of normal prior at x.
"""
function logpdf(prior::NormalPrior, x::Real)
    return dnorm(x, μ=prior.μ, σ=sqrt(prior.σ²), log=true)
end

"""
    rand(prior::NormalPrior, n::Int=1; rng=Random.GLOBAL_RNG) -> Vector

Sample from normal prior.
"""
function Base.rand(prior::NormalPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    return rnorm(n, μ=prior.μ, σ=sqrt(prior.σ²), rng=rng)
end

Statistics.mean(prior::NormalPrior) = prior.μ
Statistics.var(prior::NormalPrior) = prior.σ²

# =============================================================================

"""
    GammaPrior <: AbstractPrior

Gamma prior distribution for positive scale parameters.

    x ~ Gamma(α, β) where α is shape, β is rate

# Fields
- `α::Float64`: Shape parameter (α > 0)
- `β::Float64`: Rate parameter (β > 0)

# Properties
- E[X] = α/β
- Var[X] = α/β²
- Conjugate prior for Poisson rate and exponential scale

# Parameterization Note
We use the rate parameterization (β = 1/scale).
Some texts use scale parameterization where E[X] = α*scale.
"""
struct GammaPrior <: AbstractPrior
    α::Float64  # shape
    β::Float64  # rate

    function GammaPrior(α::Real, β::Real)
        α > 0 || throw(DomainError(α, "Shape must be positive"))
        β > 0 || throw(DomainError(β, "Rate must be positive"))
        new(Float64(α), Float64(β))
    end
end

# Default: weakly informative
GammaPrior() = GammaPrior(1.0, 1.0)

function logpdf(prior::GammaPrior, x::Real)
    x > 0 || return -Inf
    dist = Gamma(prior.α, 1/prior.β)  # Distributions.jl uses scale
    return Distributions.logpdf(dist, x)
end

function Base.rand(prior::GammaPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    dist = Gamma(prior.α, 1/prior.β)
    return rand(rng, dist, n)
end

Statistics.mean(prior::GammaPrior) = prior.α / prior.β
Statistics.var(prior::GammaPrior) = prior.α / prior.β^2

# =============================================================================

"""
    InverseGammaPrior <: AbstractPrior

Inverse Gamma prior for variance parameters.

    σ² ~ InverseGamma(α, β)

If X ~ Gamma(α, β), then 1/X ~ InverseGamma(α, β).

# Fields
- `α::Float64`: Shape parameter
- `β::Float64`: Scale parameter

# Properties
- E[σ²] = β/(α-1) for α > 1
- Mode = β/(α+1)
- Conjugate prior for normal variance with known mean
"""
struct InverseGammaPrior <: AbstractPrior
    α::Float64  # shape
    β::Float64  # scale

    function InverseGammaPrior(α::Real, β::Real)
        α > 0 || throw(DomainError(α, "Shape must be positive"))
        β > 0 || throw(DomainError(β, "Scale must be positive"))
        new(Float64(α), Float64(β))
    end
end

# Default: weakly informative
InverseGammaPrior() = InverseGammaPrior(2.0, 1.0)

function logpdf(prior::InverseGammaPrior, x::Real)
    x > 0 || return -Inf
    dist = InverseGamma(prior.α, prior.β)
    return Distributions.logpdf(dist, x)
end

function Base.rand(prior::InverseGammaPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    dist = InverseGamma(prior.α, prior.β)
    return rand(rng, dist, n)
end

function Statistics.mean(prior::InverseGammaPrior)
    prior.α > 1 || return Inf
    return prior.β / (prior.α - 1)
end

function Statistics.var(prior::InverseGammaPrior)
    prior.α > 2 || return Inf
    return prior.β^2 / ((prior.α - 1)^2 * (prior.α - 2))
end

# =============================================================================

"""
    InverseChiSquaredPrior <: AbstractPrior

Inverse chi-squared prior for variance parameters.

    σ² ~ Inv-χ²(ν)

This is InverseGamma(ν/2, 1/2).

# Fields
- `ν::Float64`: Degrees of freedom

# Properties
- E[σ²] = 1/(ν-2) for ν > 2
- As ν increases, distribution concentrates around 1/(ν-2)
"""
struct InverseChiSquaredPrior <: AbstractPrior
    ν::Float64

    function InverseChiSquaredPrior(ν::Real)
        ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
        new(Float64(ν))
    end
end

function logpdf(prior::InverseChiSquaredPrior, x::Real)
    return dinvchisq(x, prior.ν, log=true)
end

function Base.rand(prior::InverseChiSquaredPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    return rinvchisq(n, prior.ν, rng=rng)
end

function Statistics.mean(prior::InverseChiSquaredPrior)
    prior.ν > 2 || return Inf
    return 1 / (prior.ν - 2)
end

# =============================================================================

"""
    ScaledInverseChiSquaredPrior <: AbstractPrior

Scaled inverse chi-squared prior for variance parameters.

    σ² ~ Scaled-Inv-χ²(ν, s²)

This is the standard prior for variance components in Bayesian genetics.
It is equivalent to InverseGamma(ν/2, νs²/2).

# Fields
- `ν::Float64`: Degrees of freedom (controls informativeness)
- `s²::Float64`: Scale parameter (prior point estimate)

# Properties
- E[σ²] = νs²/(ν-2) for ν > 2 ≈ s² for large ν
- Mode = νs²/(ν+2) ≈ s² for large ν
- Small ν (e.g., 4) gives weakly informative prior
- Large ν gives informative prior concentrated at s²

# Choosing Parameters
- Set s² to a prior guess for the variance
- Set ν based on confidence:
  - ν = 4: Very weakly informative (finite variance)
  - ν = 10: Moderately informative
  - ν = 100: Very informative

# Example
```julia
# Prior for residual variance, centered at s² = 1.0
prior = ScaledInverseChiSquaredPrior(4.0, 1.0)

# Prior for genetic variance based on phenotypic variance
prior = ScaledInverseChiSquaredPrior(4.0, 0.5 * var_pheno)
```

# Reference
Sorensen & Gianola (2002), Section 7.2
Gelman et al. (2013), Appendix A
"""
struct ScaledInverseChiSquaredPrior <: AbstractPrior
    ν::Float64   # degrees of freedom
    s²::Float64  # scale

    function ScaledInverseChiSquaredPrior(ν::Real, s²::Real)
        ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
        s² > 0 || throw(DomainError(s², "Scale must be positive"))
        new(Float64(ν), Float64(s²))
    end
end

# Default: weakly informative
ScaledInverseChiSquaredPrior() = ScaledInverseChiSquaredPrior(4.0, 1.0)

function logpdf(prior::ScaledInverseChiSquaredPrior, x::Real)
    return dscaled_inv_chisq(x, prior.ν, prior.s², log=true)
end

function Base.rand(prior::ScaledInverseChiSquaredPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    return rscaled_inv_chisq(n, prior.ν, prior.s², rng=rng)
end

function Statistics.mean(prior::ScaledInverseChiSquaredPrior)
    prior.ν > 2 || return Inf
    return prior.ν * prior.s² / (prior.ν - 2)
end

function Statistics.var(prior::ScaledInverseChiSquaredPrior)
    prior.ν > 4 || return Inf
    μ = Statistics.mean(prior)
    return 2 * μ^2 / (prior.ν - 4)
end

"""
    mode(prior::ScaledInverseChiSquaredPrior) -> Float64

Return the mode of the scaled inverse chi-squared distribution.
"""
function mode(prior::ScaledInverseChiSquaredPrior)
    return prior.ν * prior.s² / (prior.ν + 2)
end

# =============================================================================

"""
    UniformPrior <: AbstractPrior

Uniform (flat) prior over a specified interval.

    x ~ Uniform(lower, upper)

# Fields
- `lower::Float64`: Lower bound
- `upper::Float64`: Upper bound

# Properties
- Non-informative within the interval
- Density is constant: 1/(upper - lower)
- Not conjugate (except for categorical data)
"""
struct UniformPrior <: AbstractPrior
    lower::Float64
    upper::Float64

    function UniformPrior(lower::Real, upper::Real)
        lower < upper || throw(ArgumentError("lower must be less than upper"))
        new(Float64(lower), Float64(upper))
    end
end

UniformPrior() = UniformPrior(0.0, 1.0)

function logpdf(prior::UniformPrior, x::Real)
    if x < prior.lower || x > prior.upper
        return -Inf
    end
    return -log(prior.upper - prior.lower)
end

function Base.rand(prior::UniformPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    return prior.lower .+ (prior.upper - prior.lower) .* rand(rng, n)
end

Statistics.mean(prior::UniformPrior) = (prior.lower + prior.upper) / 2
Statistics.var(prior::UniformPrior) = (prior.upper - prior.lower)^2 / 12

# =============================================================================

"""
    FlatPrior <: AbstractPrior

Improper flat (constant) prior over the real line.

    p(x) ∝ 1

# Warning
This is an improper prior (does not integrate to 1). It should only be
used when the likelihood provides sufficient information for proper posteriors.

# Usage
Represents complete prior ignorance. Often used as a default for
location parameters when no prior information is available.

# Reference
Sorensen & Gianola (2002), Section 3.3: "Jeffrey's prior"
"""
struct FlatPrior <: AbstractPrior end

function logpdf(prior::FlatPrior, x::Real)
    isfinite(x) || return -Inf
    return 0.0  # log(1) = 0
end

function Base.rand(prior::FlatPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    error("Cannot sample from improper flat prior")
end

# =============================================================================

"""
    NormalGammaPrior <: AbstractPrior

Normal-Gamma prior for joint (μ, τ) where τ = 1/σ² (precision).

    τ ~ Gamma(α, β)
    μ | τ ~ Normal(μ₀, 1/(κτ))

This is the conjugate prior for (μ, σ²) of a normal distribution.

# Fields
- `μ₀::Float64`: Prior mean for μ
- `κ::Float64`: Relative precision for μ
- `α::Float64`: Shape for precision τ
- `β::Float64`: Rate for precision τ

# Properties
- Marginal for μ is Student-t distribution
- Conjugate: posterior is also Normal-Gamma

# Reference
Murphy (2007), Conjugate Bayesian Analysis of the Gaussian Distribution
"""
struct NormalGammaPrior <: AbstractPrior
    μ₀::Float64
    κ::Float64
    α::Float64
    β::Float64

    function NormalGammaPrior(μ₀::Real, κ::Real, α::Real, β::Real)
        κ > 0 || throw(DomainError(κ, "κ must be positive"))
        α > 0 || throw(DomainError(α, "α must be positive"))
        β > 0 || throw(DomainError(β, "β must be positive"))
        new(Float64(μ₀), Float64(κ), Float64(α), Float64(β))
    end
end

# =============================================================================

"""
    NormalInverseWishartPrior <: AbstractPrior

Normal-Inverse-Wishart prior for multivariate mean and covariance.

    Σ ~ InverseWishart(ν, Ψ)
    μ | Σ ~ Normal(μ₀, Σ/κ)

Conjugate prior for (μ, Σ) of a multivariate normal distribution.

# Fields
- `μ₀::Vector{Float64}`: Prior mean vector
- `κ::Float64`: Relative precision scalar
- `ν::Float64`: Degrees of freedom for Σ
- `Ψ::Matrix{Float64}`: Scale matrix for Σ

# Reference
Sorensen & Gianola (2002), Chapter 13
"""
struct NormalInverseWishartPrior <: AbstractPrior
    μ₀::Vector{Float64}
    κ::Float64
    ν::Float64
    Ψ::Matrix{Float64}

    function NormalInverseWishartPrior(μ₀::AbstractVector, κ::Real,
                                       ν::Real, Ψ::AbstractMatrix)
        p = length(μ₀)
        κ > 0 || throw(DomainError(κ, "κ must be positive"))
        ν > p - 1 || throw(DomainError(ν, "ν must be > p-1"))
        size(Ψ) == (p, p) || throw(DimensionMismatch("Ψ must be p×p"))
        is_positive_definite(Ψ) || throw(ArgumentError("Ψ must be positive definite"))
        new(Float64.(μ₀), Float64(κ), Float64(ν), Float64.(Ψ))
    end
end

# =============================================================================

"""
    BetaPrior <: AbstractPrior

Beta prior for probabilities (values in [0, 1]).

    π ~ Beta(α, β)

# Fields
- `α::Float64`: First shape parameter
- `β::Float64`: Second shape parameter

# Properties
- E[π] = α/(α+β)
- Var[π] = αβ/((α+β)²(α+β+1))
- α = β = 1 gives Uniform(0,1)
- α = β > 1 gives symmetric unimodal distribution
- α < 1, β < 1 gives U-shaped distribution

# Applications in Genetics
- Prior for proportion of non-zero markers (π in BayesCπ)
- Prior for proportion of variance explained

# Example
```julia
# Prior centered at π = 0.1 (expect 10% of markers to have effect)
prior = BetaPrior(1.0, 9.0)  # E[π] = 1/10 = 0.1
```
"""
struct BetaPrior <: AbstractPrior
    α::Float64
    β::Float64

    function BetaPrior(α::Real, β::Real)
        α > 0 || throw(DomainError(α, "α must be positive"))
        β > 0 || throw(DomainError(β, "β must be positive"))
        new(Float64(α), Float64(β))
    end
end

BetaPrior() = BetaPrior(1.0, 1.0)  # Uniform

function logpdf(prior::BetaPrior, x::Real)
    return dbeta(x, prior.α, prior.β, log=true)
end

function Base.rand(prior::BetaPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    return rbeta(n, prior.α, prior.β, rng=rng)
end

Statistics.mean(prior::BetaPrior) = prior.α / (prior.α + prior.β)
function Statistics.var(prior::BetaPrior)
    a, b = prior.α, prior.β
    return a * b / ((a + b)^2 * (a + b + 1))
end

# =============================================================================

"""
    DirichletPrior <: AbstractPrior

Dirichlet prior for categorical probabilities.

    (π₁, ..., πₖ) ~ Dirichlet(α₁, ..., αₖ)

Multivariate generalization of Beta distribution.

# Fields
- `α::Vector{Float64}`: Concentration parameters

# Properties
- E[πⱼ] = αⱼ / ∑αᵢ
- All αⱼ = 1 gives uniform over simplex

# Applications
- Prior for mixture proportions in BayesR
- Prior for allele frequencies in population genetics
"""
struct DirichletPrior <: AbstractPrior
    α::Vector{Float64}

    function DirichletPrior(α::AbstractVector)
        all(α .> 0) || throw(DomainError(α, "All α must be positive"))
        new(Float64.(α))
    end
end

DirichletPrior(k::Int) = DirichletPrior(ones(k))

function logpdf(prior::DirichletPrior, x::AbstractVector)
    dist = Dirichlet(prior.α)
    return Distributions.logpdf(dist, x)
end

function Base.rand(prior::DirichletPrior, n::Int=1; rng=Random.GLOBAL_RNG)
    return rdirichlet(n, prior.α, rng=rng)
end

Statistics.mean(prior::DirichletPrior) = prior.α ./ sum(prior.α)

# =============================================================================
# Prior Specification Helpers
# =============================================================================

"""
    weakly_informative_variance_prior(var_estimate::Real; df::Real=4.0) -> ScaledInverseChiSquaredPrior

Create a weakly informative prior for a variance parameter.

This follows recommendations from Gelman (2006) for variance priors.

# Arguments
- `var_estimate`: Prior point estimate for the variance
- `df`: Degrees of freedom (default: 4.0 for weak informativeness)

# Returns
`ScaledInverseChiSquaredPrior` centered near `var_estimate`

# Example
```julia
# Prior for σ² with estimate 1.0
prior = weakly_informative_variance_prior(1.0)

# More informative prior
prior = weakly_informative_variance_prior(1.0, df=10.0)
```
"""
function weakly_informative_variance_prior(var_estimate::Real; df::Real=4.0)
    validate_positive(var_estimate, name="var_estimate")
    validate_positive(df, name="df")

    # Scale so that mode is approximately var_estimate
    # Mode = νs²/(ν+2), so s² = mode*(ν+2)/ν
    s² = var_estimate * (df + 2) / df

    return ScaledInverseChiSquaredPrior(df, s²)
end

"""
    genetic_variance_prior(phenotypic_variance::Real, expected_h2::Real=0.3;
                           df::Real=4.0) -> ScaledInverseChiSquaredPrior

Create a prior for genetic (additive) variance based on phenotypic variance.

# Arguments
- `phenotypic_variance`: Total phenotypic variance
- `expected_h2`: Expected heritability (default: 0.3)
- `df`: Degrees of freedom (default: 4.0)

# Returns
Prior for σ²_a centered at h² * Var_pheno

# Example
```julia
pheno_var = var(y)
prior_σ²_a = genetic_variance_prior(pheno_var, expected_h2=0.4)
```
"""
function genetic_variance_prior(phenotypic_variance::Real, expected_h2::Real=0.3;
                                 df::Real=4.0)
    validate_positive(phenotypic_variance, name="phenotypic_variance")
    validate_probability(expected_h2, name="expected_h2")

    expected_var_a = expected_h2 * phenotypic_variance
    return weakly_informative_variance_prior(expected_var_a, df=df)
end

"""
    residual_variance_prior(phenotypic_variance::Real, expected_h2::Real=0.3;
                            df::Real=4.0) -> ScaledInverseChiSquaredPrior

Create a prior for residual variance based on phenotypic variance.

# Arguments
- `phenotypic_variance`: Total phenotypic variance
- `expected_h2`: Expected heritability (default: 0.3)
- `df`: Degrees of freedom (default: 4.0)

# Returns
Prior for σ²_e centered at (1 - h²) * Var_pheno
"""
function residual_variance_prior(phenotypic_variance::Real, expected_h2::Real=0.3;
                                  df::Real=4.0)
    validate_positive(phenotypic_variance, name="phenotypic_variance")
    validate_probability(expected_h2, name="expected_h2")

    expected_var_e = (1 - expected_h2) * phenotypic_variance
    return weakly_informative_variance_prior(expected_var_e, df=df)
end

# =============================================================================
# Display Methods
# =============================================================================

function Base.show(io::IO, p::NormalPrior)
    print(io, "NormalPrior(μ=$(p.μ), σ²=$(p.σ²))")
end

function Base.show(io::IO, p::ScaledInverseChiSquaredPrior)
    print(io, "ScaledInverseChiSquaredPrior(ν=$(p.ν), s²=$(p.s²))")
end

function Base.show(io::IO, p::BetaPrior)
    print(io, "BetaPrior(α=$(p.α), β=$(p.β))")
end

function Base.show(io::IO, ::FlatPrior)
    print(io, "FlatPrior()")
end
