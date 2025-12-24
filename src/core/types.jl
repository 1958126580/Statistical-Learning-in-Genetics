# =============================================================================
# types.jl - Core type definitions and abstract type hierarchy
# =============================================================================
#
# This module defines the fundamental type hierarchy used throughout the package.
# The design follows Julia best practices with abstract types at the top and
# concrete implementations that provide efficient, specialized behavior.
#
# The type hierarchy mirrors the conceptual organization in Sorensen's textbook:
# - Models (linear, mixed, genomic)
# - Priors (for Bayesian inference)
# - Posteriors (MCMC samples and summaries)
# - Estimation results (variance components, predictions)
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019)
# =============================================================================

using LinearAlgebra
using SparseArrays

# =============================================================================
# Abstract Type Hierarchy
# =============================================================================

"""
    AbstractModel

Root abstract type for all statistical models in the package.

# Type Hierarchy
- `AbstractLinearModel`: Linear regression models
- `AbstractMixedModel`: Linear mixed models with random effects
- `AbstractGeneticModel`: Quantitative genetics models
- `AbstractGenomicModel`: Genomic prediction models
"""
abstract type AbstractModel end

"""
    AbstractLinearModel <: AbstractModel

Abstract type for linear regression models.
Subtypes include OLS, WLS, GLS, Ridge, Lasso, and Elastic Net.
"""
abstract type AbstractLinearModel <: AbstractModel end

"""
    AbstractMixedModel <: AbstractModel

Abstract type for linear mixed models with both fixed and random effects.
These models are foundational for genetic evaluation (Henderson's BLUP).
"""
abstract type AbstractMixedModel <: AbstractModel end

"""
    AbstractGeneticModel <: AbstractModel

Abstract type for quantitative genetics models.
Includes pedigree-based and molecular marker-based approaches.
"""
abstract type AbstractGeneticModel <: AbstractModel end

"""
    AbstractGenomicModel <: AbstractGeneticModel

Abstract type for genomic prediction models using marker data.
Includes GBLUP and Bayesian regression methods.
"""
abstract type AbstractGenomicModel <: AbstractGeneticModel end

"""
    AbstractPrior

Abstract type for prior distributions in Bayesian inference.

# Implementation Requirements
Subtypes should implement:
- `logpdf(prior, x)`: Log probability density
- `rand(prior)`: Random sampling
- `mean(prior)`: Prior mean (if exists)
- `var(prior)`: Prior variance (if exists)
"""
abstract type AbstractPrior end

"""
    AbstractPosterior

Abstract type for posterior distributions and MCMC samples.

# Implementation Requirements
Subtypes should provide access to:
- Samples from the posterior
- Summary statistics (mean, median, credible intervals)
- Convergence diagnostics
"""
abstract type AbstractPosterior end

"""
    AbstractMCMCResult <: AbstractPosterior

Abstract type for results from MCMC sampling algorithms.
Provides a common interface for Gibbs sampling and Metropolis-Hastings results.
"""
abstract type AbstractMCMCResult <: AbstractPosterior end

"""
    AbstractVarianceEstimator

Abstract type for variance component estimation methods.
Subtypes include ANOVA, REML, and Bayesian approaches.
"""
abstract type AbstractVarianceEstimator end

# =============================================================================
# Core Result Types
# =============================================================================

"""
    ModelFit{M<:AbstractModel, T<:Real}

Container for fitted model results with estimated parameters and diagnostics.

# Fields
- `model::M`: The model type
- `coefficients::Vector{T}`: Estimated regression coefficients
- `residuals::Vector{T}`: Model residuals
- `fitted_values::Vector{T}`: Predicted values
- `vcov::Matrix{T}`: Variance-covariance matrix of coefficients
- `sigma2::T`: Residual variance estimate
- `loglik::T`: Log-likelihood at MLE
- `n::Int`: Number of observations
- `p::Int`: Number of parameters
- `converged::Bool`: Whether estimation converged
- `iterations::Int`: Number of iterations (for iterative methods)

# Example
```julia
fit_result = fit(OrdinaryLeastSquares(), X, y)
β = fit_result.coefficients
σ² = fit_result.sigma2
```
"""
mutable struct ModelFit{M<:AbstractModel, T<:Real}
    model::M
    coefficients::Vector{T}
    residuals::Vector{T}
    fitted_values::Vector{T}
    vcov::Matrix{T}
    sigma2::T
    loglik::T
    n::Int
    p::Int
    converged::Bool
    iterations::Int

    # Optional fields for specific model types
    random_effects::Union{Nothing, Vector{T}}
    variance_components::Union{Nothing, Dict{Symbol, T}}
end

# Constructor with defaults for optional fields
function ModelFit(
    model::M,
    coefficients::Vector{T},
    residuals::Vector{T},
    fitted_values::Vector{T},
    vcov::Matrix{T},
    sigma2::T,
    loglik::T,
    n::Int,
    p::Int;
    converged::Bool=true,
    iterations::Int=0,
    random_effects::Union{Nothing, Vector{T}}=nothing,
    variance_components::Union{Nothing, Dict{Symbol, T}}=nothing
) where {M<:AbstractModel, T<:Real}
    return ModelFit{M, T}(
        model, coefficients, residuals, fitted_values, vcov,
        sigma2, loglik, n, p, converged, iterations,
        random_effects, variance_components
    )
end

"""
    MCMCChain{T<:Real}

Container for MCMC chain samples and diagnostics.

# Fields
- `samples::Matrix{T}`: Matrix of samples (iterations × parameters)
- `parameter_names::Vector{Symbol}`: Names of sampled parameters
- `niter::Int`: Total number of iterations
- `burnin::Int`: Number of burn-in samples discarded
- `thin::Int`: Thinning interval
- `acceptance_rate::T`: Acceptance rate (for MH algorithms)
- `loglik::Vector{T}`: Log-likelihood at each (stored) iteration

# Diagnostics
The chain supports convergence diagnostics including:
- Effective sample size (ESS)
- Gelman-Rubin R̂ statistic (for multiple chains)
- Geweke diagnostic
- Autocorrelation

# Example
```julia
chain = gibbs_sampler(model, niter=10000, burnin=1000)
β_samples = chain[:, :beta]
ess = effective_sample_size(chain)
```
"""
struct MCMCChain{T<:Real}
    samples::Matrix{T}
    parameter_names::Vector{Symbol}
    niter::Int
    burnin::Int
    thin::Int
    acceptance_rate::T
    loglik::Vector{T}

    function MCMCChain(
        samples::Matrix{T},
        parameter_names::Vector{Symbol},
        niter::Int,
        burnin::Int,
        thin::Int,
        acceptance_rate::T,
        loglik::Vector{T}
    ) where T<:Real
        n_stored = size(samples, 1)
        n_params = size(samples, 2)

        if length(parameter_names) != n_params
            throw(DimensionMismatch(
                "Number of parameter names ($(length(parameter_names))) " *
                "must match number of columns in samples ($n_params)"
            ))
        end

        if length(loglik) != n_stored
            throw(DimensionMismatch(
                "Length of loglik ($(length(loglik))) must match " *
                "number of stored samples ($n_stored)"
            ))
        end

        new{T}(samples, parameter_names, niter, burnin, thin,
               acceptance_rate, loglik)
    end
end

# Accessor methods for MCMCChain
Base.size(chain::MCMCChain) = size(chain.samples)
Base.length(chain::MCMCChain) = size(chain.samples, 1)
Base.getindex(chain::MCMCChain, i::Int) = chain.samples[i, :]
Base.getindex(chain::MCMCChain, i::Int, j::Int) = chain.samples[i, j]
Base.getindex(chain::MCMCChain, ::Colon, name::Symbol) = begin
    idx = findfirst(==(name), chain.parameter_names)
    isnothing(idx) && throw(KeyError(name))
    chain.samples[:, idx]
end

"""
    VarianceComponentResult{T<:Real}

Container for variance component estimation results.

# Fields
- `σ²_a::T`: Additive genetic variance
- `σ²_e::T`: Residual (environmental) variance
- `σ²_total::T`: Total phenotypic variance
- `h²::T`: Heritability estimate (σ²_a / σ²_total)
- `se_h²::T`: Standard error of heritability
- `method::Symbol`: Estimation method (:anova, :reml, :bayesian)
- `converged::Bool`: Whether estimation converged
- `iterations::Int`: Number of iterations
- `loglik::T`: Log-likelihood at convergence (for REML)

# Additional variance components (for more complex models)
- `additional_components::Dict{Symbol, T}`: Named additional variance components

# Example
```julia
result = reml_variance_components(y, X, Z, A)
h² = result.h²
σ²_a = result.σ²_a
```
"""
mutable struct VarianceComponentResult{T<:Real}
    σ²_a::T
    σ²_e::T
    σ²_total::T
    h²::T
    se_h²::T
    method::Symbol
    converged::Bool
    iterations::Int
    loglik::T
    additional_components::Dict{Symbol, T}

    function VarianceComponentResult(
        σ²_a::T,
        σ²_e::T,
        σ²_total::T,
        h²::T,
        se_h²::T,
        method::Symbol;
        converged::Bool=true,
        iterations::Int=0,
        loglik::T=T(NaN),
        additional_components::Dict{Symbol, T}=Dict{Symbol, T}()
    ) where T<:Real
        new{T}(σ²_a, σ²_e, σ²_total, h², se_h², method,
               converged, iterations, loglik, additional_components)
    end
end

"""
    GenomicPredictionResult{T<:Real}

Container for genomic prediction model results.

# Fields
- `method::Symbol`: Prediction method (:gblup, :bayesa, :bayesb, etc.)
- `gebv::Vector{T}`: Genomic estimated breeding values
- `marker_effects::Vector{T}`: Estimated marker effects
- `intercept::T`: Model intercept
- `σ²_g::T`: Genetic variance
- `σ²_e::T`: Residual variance
- `h²::T`: Estimated heritability
- `prediction_accuracy::T`: Cross-validation accuracy
- `converged::Bool`: Whether estimation converged

# For Bayesian methods
- `posterior_samples::Union{Nothing, MCMCChain{T}}`: MCMC samples
- `pip::Vector{T}`: Posterior inclusion probabilities (for variable selection)

# Example
```julia
result = fit(BayesA, y, X, niter=50000)
gebv = result.gebv
accuracy = result.prediction_accuracy
```
"""
mutable struct GenomicPredictionResult{T<:Real}
    method::Symbol
    gebv::Vector{T}
    marker_effects::Vector{T}
    intercept::T
    σ²_g::T
    σ²_e::T
    h²::T
    prediction_accuracy::T
    converged::Bool
    posterior_samples::Union{Nothing, MCMCChain{T}}
    pip::Vector{T}

    function GenomicPredictionResult(
        method::Symbol,
        gebv::Vector{T},
        marker_effects::Vector{T},
        intercept::T,
        σ²_g::T,
        σ²_e::T,
        h²::T;
        prediction_accuracy::T=T(NaN),
        converged::Bool=true,
        posterior_samples::Union{Nothing, MCMCChain{T}}=nothing,
        pip::Vector{T}=T[]
    ) where T<:Real
        new{T}(method, gebv, marker_effects, intercept, σ²_g, σ²_e, h²,
               prediction_accuracy, converged, posterior_samples, pip)
    end
end

# =============================================================================
# Concrete Model Types
# =============================================================================

"""
    OrdinaryLeastSquares <: AbstractLinearModel

Ordinary least squares linear regression model.

Estimates β by minimizing ∑(yᵢ - xᵢ'β)² leading to the solution:
    β̂ = (X'X)⁻¹X'y

# Reference
Sorensen & Gianola (2019), Chapter 4: Linear Models
"""
struct OrdinaryLeastSquares <: AbstractLinearModel end

"""
    WeightedLeastSquares <: AbstractLinearModel

Weighted least squares with known weights.
Minimizes ∑wᵢ(yᵢ - xᵢ'β)² where wᵢ are known weights.
"""
struct WeightedLeastSquares <: AbstractLinearModel
    weights::Vector{Float64}
end

"""
    GeneralizedLeastSquares <: AbstractLinearModel

Generalized least squares with known covariance structure.
For y = Xβ + ε with Var(ε) = σ²V where V is known.
"""
struct GeneralizedLeastSquares <: AbstractLinearModel
    V::Matrix{Float64}
end

"""
    RidgeRegression <: AbstractLinearModel

Ridge regression with L2 penalty.
Minimizes ||y - Xβ||² + λ||β||² for penalty parameter λ.

# Fields
- `λ::Float64`: Ridge penalty parameter
"""
struct RidgeRegression <: AbstractLinearModel
    λ::Float64

    function RidgeRegression(λ::Real)
        λ ≥ 0 || throw(DomainError(λ, "Ridge penalty must be non-negative"))
        new(Float64(λ))
    end
end

"""
    LassoRegression <: AbstractLinearModel

LASSO regression with L1 penalty.
Minimizes ||y - Xβ||² + λ||β||₁ for penalty parameter λ.

# Fields
- `λ::Float64`: LASSO penalty parameter
"""
struct LassoRegression <: AbstractLinearModel
    λ::Float64

    function LassoRegression(λ::Real)
        λ ≥ 0 || throw(DomainError(λ, "LASSO penalty must be non-negative"))
        new(Float64(λ))
    end
end

"""
    ElasticNet <: AbstractLinearModel

Elastic net regression combining L1 and L2 penalties.
Minimizes ||y - Xβ||² + λ(α||β||₁ + (1-α)||β||²/2)

# Fields
- `λ::Float64`: Overall penalty strength
- `α::Float64`: Mixing parameter (α=1 is Lasso, α=0 is Ridge)
"""
struct ElasticNet <: AbstractLinearModel
    λ::Float64
    α::Float64

    function ElasticNet(λ::Real, α::Real)
        λ ≥ 0 || throw(DomainError(λ, "Penalty must be non-negative"))
        0 ≤ α ≤ 1 || throw(DomainError(α, "Mixing parameter must be in [0,1]"))
        new(Float64(λ), Float64(α))
    end
end

"""
    LinearMixedModel <: AbstractMixedModel

Linear mixed model: y = Xβ + Zu + ε

Where:
- y: n×1 vector of observations
- X: n×p design matrix for fixed effects
- β: p×1 vector of fixed effects
- Z: n×q design matrix for random effects
- u: q×1 vector of random effects ~ N(0, Gσ²_u)
- ε: n×1 vector of residuals ~ N(0, Rσ²_e)

# Reference
Henderson (1984); Sorensen & Gianola (2019), Chapter 5
"""
struct LinearMixedModel <: AbstractMixedModel
    X::Matrix{Float64}
    Z::Matrix{Float64}
    G::Matrix{Float64}  # Relationship/correlation matrix for random effects
    R::Matrix{Float64}  # Residual correlation matrix

    function LinearMixedModel(X::AbstractMatrix, Z::AbstractMatrix;
                               G::Union{Nothing, AbstractMatrix}=nothing,
                               R::Union{Nothing, AbstractMatrix}=nothing)
        n = size(X, 1)
        q = size(Z, 2)

        size(Z, 1) == n || throw(DimensionMismatch(
            "Z must have same number of rows as X"
        ))

        G_mat = isnothing(G) ? Matrix{Float64}(I, q, q) : Matrix{Float64}(G)
        R_mat = isnothing(R) ? Matrix{Float64}(I, n, n) : Matrix{Float64}(R)

        new(Matrix{Float64}(X), Matrix{Float64}(Z), G_mat, R_mat)
    end
end

# =============================================================================
# Genomic Model Types
# =============================================================================

"""
    GBLUP <: AbstractGenomicModel

Genomic BLUP using a genomic relationship matrix (GRM).

GBLUP is equivalent to RR-BLUP when using all markers to construct the GRM.
The model is: y = Xβ + Zu + ε where u ~ N(0, Gσ²_u)
and G is the genomic relationship matrix computed from marker data.

# Reference
VanRaden (2008); Sorensen & Gianola (2019), Chapter 11
"""
struct GBLUP <: AbstractGenomicModel end

"""
    BayesA <: AbstractGenomicModel

Bayesian regression with marker-specific variances (BayesA).

Each marker effect βⱼ is assigned its own variance σ²ⱼ:
    βⱼ | σ²ⱼ ~ N(0, σ²ⱼ)
    σ²ⱼ ~ Scaled-Inv-χ²(ν, S)

This allows different shrinkage for each marker, accommodating markers
with different effect sizes.

# Fields
- `ν::Float64`: Degrees of freedom for scaled inverse chi-squared prior
- `S::Float64`: Scale parameter

# Reference
Meuwissen et al. (2001); Sorensen & Gianola (2019), Chapter 11
"""
struct BayesA <: AbstractGenomicModel
    ν::Float64
    S::Float64

    function BayesA(; ν::Real=4.0, S::Real=1.0)
        ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
        S > 0 || throw(DomainError(S, "Scale must be positive"))
        new(Float64(ν), Float64(S))
    end
end

"""
    BayesB <: AbstractGenomicModel

BayesB: BayesA with variable selection via mixture prior.

Each marker has probability π of having zero effect and (1-π) of being included:
    βⱼ | σ²ⱼ, δⱼ ~ N(0, σ²ⱼ) if δⱼ = 1
    βⱼ = 0 if δⱼ = 0
    δⱼ ~ Bernoulli(1 - π)
    σ²ⱼ | δⱼ=1 ~ Scaled-Inv-χ²(ν, S)

# Fields
- `π::Float64`: Prior probability of zero effect
- `ν::Float64`: Degrees of freedom
- `S::Float64`: Scale parameter

# Reference
Meuwissen et al. (2001)
"""
struct BayesB <: AbstractGenomicModel
    π::Float64
    ν::Float64
    S::Float64

    function BayesB(; π::Real=0.95, ν::Real=4.0, S::Real=1.0)
        0 ≤ π ≤ 1 || throw(DomainError(π, "π must be in [0,1]"))
        ν > 0 || throw(DomainError(ν, "Degrees of freedom must be positive"))
        S > 0 || throw(DomainError(S, "Scale must be positive"))
        new(Float64(π), Float64(ν), Float64(S))
    end
end

"""
    BayesC <: AbstractGenomicModel

BayesC: Variable selection with common variance for included markers.

    βⱼ | σ²_β, δⱼ ~ N(0, σ²_β) if δⱼ = 1
    βⱼ = 0 if δⱼ = 0
    δⱼ ~ Bernoulli(1 - π)

Unlike BayesB, all included markers share a common variance σ²_β.

# Fields
- `π::Float64`: Prior probability of zero effect

# Reference
Habier et al. (2011)
"""
struct BayesC <: AbstractGenomicModel
    π::Float64

    function BayesC(; π::Real=0.95)
        0 ≤ π ≤ 1 || throw(DomainError(π, "π must be in [0,1]"))
        new(Float64(π))
    end
end

"""
    BayesCpi <: AbstractGenomicModel

BayesCπ: BayesC with π estimated from the data.

Extends BayesC by treating π as unknown with a Beta prior:
    π ~ Beta(α, β)

# Fields
- `α::Float64`: First Beta prior parameter
- `β::Float64`: Second Beta prior parameter

# Reference
Habier et al. (2011)
"""
struct BayesCpi <: AbstractGenomicModel
    α::Float64
    β::Float64

    function BayesCpi(; α::Real=1.0, β::Real=1.0)
        α > 0 || throw(DomainError(α, "α must be positive"))
        β > 0 || throw(DomainError(β, "β must be positive"))
        new(Float64(α), Float64(β))
    end
end

"""
    BayesLasso <: AbstractGenomicModel

Bayesian LASSO regression for genomic prediction.

Implements the Bayesian LASSO where marker effects have independent
Laplace (double exponential) priors, which can be represented as
scale mixtures of normals.

# Fields
- `λ::Float64`: LASSO penalty parameter

# Reference
Park & Casella (2008); Sorensen & Gianola (2019)
"""
struct BayesLasso <: AbstractGenomicModel
    λ::Float64

    function BayesLasso(; λ::Real=1.0)
        λ > 0 || throw(DomainError(λ, "λ must be positive"))
        new(Float64(λ))
    end
end

"""
    BayesR <: AbstractGenomicModel

BayesR: Multi-class mixture model for marker effects.

Marker effects come from a mixture of normal distributions with
different variances representing different effect size classes.

# Fields
- `classes::Vector{Float64}`: Variance multipliers for each class
- `initial_π::Vector{Float64}`: Initial mixture proportions

# Reference
Erbe et al. (2012)
"""
struct BayesR <: AbstractGenomicModel
    classes::Vector{Float64}
    initial_π::Vector{Float64}

    function BayesR(; classes::Vector{<:Real}=[0.0, 0.0001, 0.001, 0.01],
                     initial_π::Union{Nothing, Vector{<:Real}}=nothing)
        length(classes) ≥ 2 || throw(ArgumentError("At least 2 classes required"))
        π = isnothing(initial_π) ? fill(1.0/length(classes), length(classes)) : Float64.(initial_π)
        length(π) == length(classes) || throw(DimensionMismatch(
            "Length of initial_π must match number of classes"
        ))
        sum(π) ≈ 1.0 || throw(ArgumentError("initial_π must sum to 1"))
        new(Float64.(classes), π)
    end
end

# =============================================================================
# Pedigree and Relationship Types
# =============================================================================

"""
    Pedigree

Container for pedigree information.

# Fields
- `id::Vector{String}`: Individual identifiers
- `sire::Vector{Union{String, Nothing}}`: Sire identifiers
- `dam::Vector{Union{String, Nothing}}`: Dam identifiers
- `n::Int`: Number of individuals

# Optional fields
- `generation::Vector{Int}`: Generation numbers
- `sex::Vector{Symbol}`: Sex (:male, :female, :unknown)
- `inbreeding::Vector{Float64}`: Inbreeding coefficients
"""
struct Pedigree
    id::Vector{String}
    sire::Vector{Union{String, Nothing}}
    dam::Vector{Union{String, Nothing}}
    n::Int
    generation::Vector{Int}
    sex::Vector{Symbol}
    inbreeding::Vector{Float64}

    function Pedigree(id::Vector{<:AbstractString},
                      sire::Vector,
                      dam::Vector;
                      generation::Union{Nothing, Vector{Int}}=nothing,
                      sex::Union{Nothing, Vector{Symbol}}=nothing,
                      inbreeding::Union{Nothing, Vector{<:Real}}=nothing)
        n = length(id)
        length(sire) == n || throw(DimensionMismatch("sire length must match id"))
        length(dam) == n || throw(DimensionMismatch("dam length must match id"))

        gen = isnothing(generation) ? zeros(Int, n) : generation
        sx = isnothing(sex) ? fill(:unknown, n) : sex
        f = isnothing(inbreeding) ? zeros(Float64, n) : Float64.(inbreeding)

        new(String.(id),
            [ismissing(s) || isnothing(s) || s == "" ? nothing : String(s) for s in sire],
            [ismissing(d) || isnothing(d) || d == "" ? nothing : String(d) for d in dam],
            n, gen, sx, f)
    end
end

"""
    GenotypeData

Container for genotype data (marker information).

# Fields
- `genotypes::Matrix{Float64}`: n×m matrix of genotypes (individuals × markers)
- `sample_ids::Vector{String}`: Individual identifiers
- `marker_ids::Vector{String}`: Marker identifiers
- `chromosomes::Vector{Int}`: Chromosome for each marker
- `positions::Vector{Float64}`: Physical or genetic position
- `alleles::Vector{Tuple{String, String}}`: Reference and alternate alleles
- `maf::Vector{Float64}`: Minor allele frequencies

The genotype matrix can contain:
- Allele counts: 0, 1, 2 (number of reference alleles)
- Centered genotypes: genotype - 2p where p is allele frequency
- Standardized genotypes: (genotype - 2p) / √(2p(1-p))
"""
struct GenotypeData
    genotypes::Matrix{Float64}
    sample_ids::Vector{String}
    marker_ids::Vector{String}
    chromosomes::Vector{Int}
    positions::Vector{Float64}
    alleles::Vector{Tuple{String, String}}
    maf::Vector{Float64}

    function GenotypeData(genotypes::AbstractMatrix{<:Real},
                          sample_ids::Vector{<:AbstractString},
                          marker_ids::Vector{<:AbstractString};
                          chromosomes::Union{Nothing, Vector{Int}}=nothing,
                          positions::Union{Nothing, Vector{<:Real}}=nothing,
                          alleles::Union{Nothing, Vector{Tuple{String,String}}}=nothing)
        n, m = size(genotypes)
        length(sample_ids) == n || throw(DimensionMismatch("sample_ids length mismatch"))
        length(marker_ids) == m || throw(DimensionMismatch("marker_ids length mismatch"))

        chr = isnothing(chromosomes) ? zeros(Int, m) : chromosomes
        pos = isnothing(positions) ? zeros(Float64, m) : Float64.(positions)
        al = isnothing(alleles) ? fill(("A", "B"), m) : alleles

        # Compute MAF
        maf_vals = vec(mean(genotypes, dims=1)) ./ 2
        maf_vals = min.(maf_vals, 1.0 .- maf_vals)

        new(Matrix{Float64}(genotypes), String.(sample_ids), String.(marker_ids),
            chr, pos, al, maf_vals)
    end
end

# =============================================================================
# Utility Functions for Types
# =============================================================================

"""
    nobs(fit::ModelFit)

Return the number of observations in a fitted model.
"""
nobs(fit::ModelFit) = fit.n

"""
    nparams(fit::ModelFit)

Return the number of parameters in a fitted model.
"""
nparams(fit::ModelFit) = fit.p

"""
    coef(fit::ModelFit)

Extract estimated coefficients from a fitted model.
"""
coef(fit::ModelFit) = fit.coefficients

"""
    residuals(fit::ModelFit)

Extract residuals from a fitted model.
"""
residuals(fit::ModelFit) = fit.residuals

"""
    fitted(fit::ModelFit)

Extract fitted values from a fitted model.
"""
fitted(fit::ModelFit) = fit.fitted_values

"""
    vcov(fit::ModelFit)

Extract variance-covariance matrix of coefficients.
"""
vcov(fit::ModelFit) = fit.vcov

"""
    loglik(fit::ModelFit)

Extract log-likelihood at the MLE.
"""
loglik(fit::ModelFit) = fit.loglik
