# =============================================================================
# gibbs.jl - Gibbs Sampling for Bayesian Inference
# =============================================================================
#
# Gibbs sampling is a Markov Chain Monte Carlo (MCMC) method that samples
# from joint distributions by iteratively sampling from full conditional
# distributions. It is the workhorse of Bayesian genetics.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2002), Chapter 11
# =============================================================================

using LinearAlgebra
using Statistics
using Random
using ProgressMeter

# =============================================================================
# Generic Gibbs Sampler
# =============================================================================

"""
    gibbs_sampler(initial_state::AbstractDict, conditionals::AbstractDict;
                  niter::Int=10000, burnin::Int=1000, thin::Int=1,
                  rng::AbstractRNG=Random.GLOBAL_RNG,
                  verbose::Bool=true) -> MCMCChain

Generic Gibbs sampler for arbitrary models.

# Arguments
- `initial_state`: Dictionary of initial parameter values
- `conditionals`: Dictionary of sampling functions, each taking current state
  and returning a sample from the full conditional
- `niter`: Total iterations
- `burnin`: Burn-in iterations
- `thin`: Thinning interval
- `rng`: Random number generator
- `verbose`: Show progress

# Returns
MCMCChain with posterior samples

# Example
```julia
# Simple normal mean-variance model
initial = Dict(:μ => 0.0, :σ² => 1.0)

conditionals = Dict(
    :μ => state -> sample_mu_conditional(data, state[:σ²]),
    :σ² => state -> sample_sigma2_conditional(data, state[:μ])
)

chain = gibbs_sampler(initial, conditionals, niter=10000)
```
"""
function gibbs_sampler(initial_state::AbstractDict,
                       conditionals::AbstractDict;
                       niter::Int=10000, burnin::Int=1000, thin::Int=1,
                       rng::AbstractRNG=Random.GLOBAL_RNG,
                       verbose::Bool=true)

    param_names = collect(keys(initial_state))
    n_params = length(param_names)
    n_stored = div(niter - burnin, thin)

    # Validate
    for name in param_names
        haskey(conditionals, name) || throw(ArgumentError(
            "No conditional provided for parameter $name"
        ))
    end

    # Storage
    samples = Matrix{Float64}(undef, n_stored, n_params)
    loglik = Vector{Float64}(undef, n_stored)

    # Initialize state
    state = copy(initial_state)

    sample_idx = 0
    prog = verbose ? Progress(niter, desc="Gibbs Sampling: ") : nothing

    for iter in 1:niter
        # Sample each parameter from its conditional
        for name in param_names
            state[name] = conditionals[name](state, rng)
        end

        # Store samples after burn-in
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            for (j, name) in enumerate(param_names)
                samples[sample_idx, j] = state[name]
            end
            loglik[sample_idx] = 0.0  # Placeholder
        end

        verbose && next!(prog)
    end

    return MCMCChain(
        samples,
        [Symbol(n) for n in param_names],
        niter,
        burnin,
        thin,
        1.0,  # Acceptance rate is 1 for Gibbs
        loglik
    )
end

# =============================================================================
# Gibbs Sampler for Linear Regression
# =============================================================================

"""
    gibbs_linear_regression(y::AbstractVector, X::AbstractMatrix;
                            prior_β::Union{NormalPrior, Nothing}=nothing,
                            prior_σ²::Union{ScaledInverseChiSquaredPrior, Nothing}=nothing,
                            niter::Int=10000, burnin::Int=1000, thin::Int=1,
                            rng::AbstractRNG=Random.GLOBAL_RNG) -> MCMCChain

Gibbs sampler for Bayesian linear regression.

# Model
    y = Xβ + ε
    ε ~ N(0, σ²I)
    β ~ N(μ₀, Σ₀)
    σ² ~ Scaled-Inv-χ²(ν, s²)

# Algorithm
Iterate:
1. Sample β | σ², y from multivariate normal
2. Sample σ² | β, y from scaled inverse chi-squared

# Arguments
- `y`: Response vector (n × 1)
- `X`: Design matrix (n × p)
- `prior_β`: Prior for coefficients
- `prior_σ²`: Prior for residual variance
- `niter`, `burnin`, `thin`: MCMC parameters

# Returns
MCMCChain with samples of β and σ²

# Reference
Sorensen & Gianola (2002), Chapter 11
"""
function gibbs_linear_regression(y::AbstractVector{T}, X::AbstractMatrix{T};
                                  prior_β::Union{NormalPrior, Nothing}=nothing,
                                  prior_σ²::Union{ScaledInverseChiSquaredPrior, Nothing}=nothing,
                                  niter::Int=10000, burnin::Int=1000, thin::Int=1,
                                  rng::AbstractRNG=Random.GLOBAL_RNG,
                                  verbose::Bool=true) where T<:Real

    n, p = size(X)
    n_stored = div(niter - burnin, thin)

    # Default priors
    if isnothing(prior_β)
        prior_β = NormalPrior(0.0, DEFAULT_PRIOR_VAR)
    end
    if isnothing(prior_σ²)
        prior_σ² = weakly_informative_variance_prior(var(y))
    end

    # Pre-compute
    XtX = X' * X
    Xty = X' * y

    # Prior precision
    prior_prec = (1.0 / prior_β.σ²) * I(p)
    prior_mean = fill(prior_β.μ, p)

    # Storage
    β_samples = Matrix{T}(undef, n_stored, p)
    σ²_samples = Vector{T}(undef, n_stored)
    loglik = Vector{T}(undef, n_stored)

    # Initialize
    β = zeros(T, p)
    σ² = var(y)

    sample_idx = 0
    prog = verbose ? Progress(niter, desc="Gibbs Linear Regression: ") : nothing

    for iter in 1:niter
        # Sample β | σ², y
        post_prec = XtX / σ² + prior_prec
        post_var = inv(Symmetric(post_prec))
        post_mean = post_var * (Xty / σ² + prior_prec * prior_mean)

        chol = cholesky(Symmetric(post_var))
        β = post_mean + chol.L * randn(rng, p)

        # Sample σ² | β, y
        residuals = y - X * β
        ss = sum(residuals.^2)
        ν_n = prior_σ².ν + n
        s²_n = (prior_σ².ν * prior_σ².s² + ss) / ν_n
        σ² = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            β_samples[sample_idx, :] = β
            σ²_samples[sample_idx] = σ²
            loglik[sample_idx] = sum(dnorm.(residuals, μ=0.0, σ=sqrt(σ²), log=true))
        end

        verbose && next!(prog)
    end

    # Combine samples
    all_samples = hcat(β_samples, σ²_samples)
    param_names = vcat([Symbol("β_$j") for j in 1:p], [:σ²])

    return MCMCChain(all_samples, param_names, niter, burnin, thin, 1.0, loglik)
end

# =============================================================================
# Gibbs Sampler for Mixed Model
# =============================================================================

"""
    gibbs_mixed_model(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix,
                      A::AbstractMatrix;
                      niter::Int=50000, burnin::Int=5000, thin::Int=10,
                      prior_σ²_a::Union{Nothing, ScaledInverseChiSquaredPrior}=nothing,
                      prior_σ²_e::Union{Nothing, ScaledInverseChiSquaredPrior}=nothing,
                      rng::AbstractRNG=Random.GLOBAL_RNG) -> NamedTuple

Gibbs sampler for the linear mixed model (animal model).

# Model
    y = Xβ + Za + ε
    a ~ N(0, Aσ²_a)
    ε ~ N(0, Iσ²_e)

# Algorithm
Iterate:
1. Sample β | rest from multivariate normal
2. Sample a | rest from multivariate normal
3. Sample σ²_a | a from scaled inverse chi-squared
4. Sample σ²_e | ε from scaled inverse chi-squared

# Arguments
- `y`: Phenotypes
- `X`: Fixed effects design
- `Z`: Random effects design
- `A`: Relationship matrix
- `niter`, `burnin`, `thin`: MCMC parameters
- `prior_σ²_a`, `prior_σ²_e`: Variance priors

# Returns
Named tuple with:
- `β_samples`: Fixed effects samples
- `a_samples`: Breeding value samples
- `σ²_a_samples`: Genetic variance samples
- `σ²_e_samples`: Residual variance samples

# Reference
Sorensen & Gianola (2002), Chapter 13
"""
function gibbs_mixed_model(y::AbstractVector{T}, X::AbstractMatrix{T},
                           Z::AbstractMatrix{T}, A::AbstractMatrix{T};
                           niter::Int=50000, burnin::Int=5000, thin::Int=10,
                           prior_σ²_a::Union{Nothing, ScaledInverseChiSquaredPrior}=nothing,
                           prior_σ²_e::Union{Nothing, ScaledInverseChiSquaredPrior}=nothing,
                           rng::AbstractRNG=Random.GLOBAL_RNG,
                           verbose::Bool=true) where T<:Real

    n, p = size(X)
    q = size(Z, 2)
    n_stored = div(niter - burnin, thin)

    # Default priors
    if isnothing(prior_σ²_a)
        prior_σ²_a = weakly_informative_variance_prior(0.3 * var(y))
    end
    if isnothing(prior_σ²_e)
        prior_σ²_e = weakly_informative_variance_prior(0.7 * var(y))
    end

    # Pre-compute
    A_inv = inv(Symmetric(A))

    # Storage
    β_samples = Matrix{T}(undef, n_stored, p)
    a_samples = Matrix{T}(undef, n_stored, q)
    σ²_a_samples = Vector{T}(undef, n_stored)
    σ²_e_samples = Vector{T}(undef, n_stored)

    # Initialize
    β = zeros(T, p)
    a = zeros(T, q)
    σ²_a = 0.3 * var(y)
    σ²_e = 0.7 * var(y)

    sample_idx = 0
    prog = verbose ? Progress(niter, desc="Gibbs Mixed Model: ") : nothing

    for iter in 1:niter
        # Variance ratio
        λ = σ²_e / σ²_a

        # Sample β | a, σ²_e
        y_adj = y - Z * a
        post_var_β = σ²_e * inv(Symmetric(X' * X))
        post_mean_β = X \ y_adj

        chol_β = cholesky(Symmetric(post_var_β))
        β = post_mean_β + chol_β.L * randn(rng, p)

        # Sample a | β, σ²_a, σ²_e
        y_adj = y - X * β
        lhs = Z' * Z / σ²_e + A_inv / σ²_a
        rhs = Z' * y_adj / σ²_e

        post_var_a = inv(Symmetric(lhs))
        post_mean_a = post_var_a * rhs

        chol_a = safe_cholesky(Symmetric(post_var_a))
        a = post_mean_a + chol_a.L * randn(rng, q)

        # Sample σ²_a | a
        ss_a = a' * A_inv * a
        ν_n = prior_σ²_a.ν + q
        s²_n = (prior_σ²_a.ν * prior_σ²_a.s² + ss_a) / ν_n
        σ²_a = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Sample σ²_e | β, a
        residuals = y - X * β - Z * a
        ss_e = sum(residuals.^2)
        ν_n = prior_σ²_e.ν + n
        s²_n = (prior_σ²_e.ν * prior_σ²_e.s² + ss_e) / ν_n
        σ²_e = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            β_samples[sample_idx, :] = β
            a_samples[sample_idx, :] = a
            σ²_a_samples[sample_idx] = σ²_a
            σ²_e_samples[sample_idx] = σ²_e
        end

        verbose && next!(prog)
    end

    # Posterior means
    β_mean = vec(mean(β_samples, dims=1))
    a_mean = vec(mean(a_samples, dims=1))
    σ²_a_mean = mean(σ²_a_samples)
    σ²_e_mean = mean(σ²_e_samples)
    h²_samples = σ²_a_samples ./ (σ²_a_samples .+ σ²_e_samples)

    return (
        β_samples = β_samples,
        a_samples = a_samples,
        σ²_a_samples = σ²_a_samples,
        σ²_e_samples = σ²_e_samples,
        β_mean = β_mean,
        a_mean = a_mean,
        σ²_a_mean = σ²_a_mean,
        σ²_e_mean = σ²_e_mean,
        h²_mean = mean(h²_samples),
        h²_samples = h²_samples
    )
end

# =============================================================================
# Single-Site Gibbs Updates
# =============================================================================

"""
    gibbs_update_normal(prior_mean::Real, prior_var::Real,
                        data_sum::Real, data_n::Int, σ²::Real;
                        rng::AbstractRNG=Random.GLOBAL_RNG) -> Real

Single Gibbs update for normal mean with conjugate normal prior.

# Model
    xᵢ | μ ~ N(μ, σ²), i = 1,...,n
    μ ~ N(μ₀, σ²₀)

# Posterior
    μ | x ~ N(μ_n, σ²_n)
"""
function gibbs_update_normal(prior_mean::Real, prior_var::Real,
                             data_sum::Real, data_n::Int, σ²::Real;
                             rng::AbstractRNG=Random.GLOBAL_RNG)
    # Posterior precision
    τ₀ = 1 / prior_var
    τ_data = data_n / σ²
    τ_n = τ₀ + τ_data

    # Posterior mean and variance
    μ_n = (τ₀ * prior_mean + τ_data * (data_sum / data_n)) / τ_n
    σ²_n = 1 / τ_n

    return μ_n + sqrt(σ²_n) * randn(rng)
end

"""
    gibbs_update_variance(prior_df::Real, prior_scale::Real,
                          ss::Real, n::Int;
                          rng::AbstractRNG=Random.GLOBAL_RNG) -> Real

Single Gibbs update for variance with conjugate scaled inverse chi-squared prior.

# Model
    xᵢ | σ² ~ N(0, σ²)
    σ² ~ Scaled-Inv-χ²(ν₀, s²₀)

# Posterior
    σ² | x ~ Scaled-Inv-χ²(ν_n, s²_n)
"""
function gibbs_update_variance(prior_df::Real, prior_scale::Real,
                               ss::Real, n::Int;
                               rng::AbstractRNG=Random.GLOBAL_RNG)
    ν_n = prior_df + n
    s²_n = (prior_df * prior_scale + ss) / ν_n
    return rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]
end
